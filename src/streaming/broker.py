"""Dual-mode Streaming Broker Abstraction (In-Memory, Local JSONL Topics, and Kafka/Redpanda)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterator

from src.config import ALL_TOPICS


class StreamBroker(ABC):
    """Abstract Kafka-compatible topic broker for streaming pipelines."""

    @abstractmethod
    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        """Append a JSON-serializable payload to a topic."""

    @abstractmethod
    def consume(self, topic: str, max_messages: int | None = None) -> list[dict[str, Any]]:
        """Consume available unread messages from a topic."""

    @abstractmethod
    def read_all(self, topic: str) -> list[dict[str, Any]]:
        """Return all persisted messages on a topic (for evaluation/dashboard sinks)."""

    @abstractmethod
    def count(self, topic: str) -> int:
        """Return total number of messages published to a topic."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all topics and offsets."""


class InMemoryTopicBroker(StreamBroker):
    """Zero-overhead O(1) in-memory topic broker for unit tests and high-throughput benchmarks."""

    def __init__(self) -> None:
        self._topics: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._offsets: dict[str, int] = defaultdict(int)
        for topic in ALL_TOPICS:
            self._topics[topic] = []
            self._offsets[topic] = 0

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        self._topics[topic].append(payload)

    def consume(self, topic: str, max_messages: int | None = None) -> list[dict[str, Any]]:
        msgs = self._topics[topic]
        offset = self._offsets[topic]
        if offset >= len(msgs):
            return []
        end = len(msgs) if max_messages is None else min(len(msgs), offset + max_messages)
        batch = msgs[offset:end]
        self._offsets[topic] = end
        return batch

    def read_all(self, topic: str) -> list[dict[str, Any]]:
        return list(self._topics[topic])

    def count(self, topic: str) -> int:
        return len(self._topics[topic])

    def reset(self) -> None:
        self._topics.clear()
        self._offsets.clear()
        for topic in ALL_TOPICS:
            self._topics[topic] = []
            self._offsets[topic] = 0


class LocalFileTopicBroker(StreamBroker):
    """Append-only JSONL topic broker enabling multi-process streaming without Docker."""

    def __init__(self, base_dir: Path | str = "data/streams", clear_on_init: bool = False) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._byte_offsets: dict[str, int] = defaultdict(int)
        self._counts: dict[str, int] = defaultdict(int)
        if clear_on_init:
            self.reset()
        else:
            for topic in ALL_TOPICS:
                self._topic_path(topic).touch(exist_ok=True)

    def _topic_path(self, topic: str) -> Path:
        return self.base_dir / f"{topic}.jsonl"

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        path = self._topic_path(topic)
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
        self._counts[topic] += 1

    def consume(self, topic: str, max_messages: int | None = None) -> list[dict[str, Any]]:
        path = self._topic_path(topic)
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        offset = self._byte_offsets[topic]
        with path.open("r", encoding="utf-8") as fh:
            fh.seek(offset)
            while True:
                if max_messages is not None and len(records) >= max_messages:
                    break
                line = fh.readline()
                if not line:
                    break
                line = line.strip()
                if line:
                    records.append(json.loads(line))
            self._byte_offsets[topic] = fh.tell()
        return records

    def read_all(self, topic: str) -> list[dict[str, Any]]:
        path = self._topic_path(topic)
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def count(self, topic: str) -> int:
        path = self._topic_path(topic)
        if not path.exists():
            return 0
        with path.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())

    def reset(self) -> None:
        self._byte_offsets.clear()
        self._counts.clear()
        for topic in ALL_TOPICS:
            path = self._topic_path(topic)
            path.write_text("", encoding="utf-8")


class KafkaTopicBroker(StreamBroker):
    """Apache Kafka / Redpanda broker wrapper using confluent-kafka (for Docker deployments)."""

    def __init__(self, bootstrap_servers: str = "localhost:19092", group_id: str = "uq-online-worker") -> None:
        try:
            from confluent_kafka import Consumer, Producer
        except ImportError as exc:
            raise ImportError(
                "confluent-kafka is required for broker_mode='kafka'. "
                "Install it with `pip install confluent-kafka` or use broker_mode='memory'/'file'."
            ) from exc

        self.bootstrap_servers = bootstrap_servers
        self._producer = Producer({"bootstrap.servers": bootstrap_servers})
        self._consumer = Consumer(
            {
                "bootstrap.servers": bootstrap_servers,
                "group.id": group_id,
                "auto.offset.reset": "earliest",
            }
        )
        self._subscribed_topics: set[str] = set()
        self._local_mirror: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=50_000))
        self._counts: dict[str, int] = defaultdict(int)

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._producer.produce(topic, value=encoded)
        self._producer.poll(0)
        self._local_mirror[topic].append(payload)
        self._counts[topic] += 1

    def flush(self) -> None:
        self._producer.flush(timeout=5.0)

    def consume(self, topic: str, max_messages: int | None = None) -> list[dict[str, Any]]:
        if topic not in self._subscribed_topics:
            self._subscribed_topics.add(topic)
            self._consumer.subscribe(sorted(self._subscribed_topics))
        limit = max_messages if max_messages is not None else 100
        records: list[dict[str, Any]] = []
        for _ in range(limit):
            msg = self._consumer.poll(timeout=0.01)
            if msg is None or msg.error():
                break
            records.append(json.loads(msg.value().decode("utf-8")))
        return records

    def read_all(self, topic: str) -> list[dict[str, Any]]:
        return list(self._local_mirror[topic])

    def count(self, topic: str) -> int:
        return self._counts[topic]

    def reset(self) -> None:
        self._local_mirror.clear()
        self._counts.clear()


def create_broker(
    mode: str = "memory",
    stream_dir: Path | str = "data/streams",
    kafka_bootstrap_servers: str = "localhost:19092",
    clear_on_init: bool = True,
) -> StreamBroker:
    """Factory function returning the requested StreamBroker backend."""
    if mode == "memory":
        return InMemoryTopicBroker()
    if mode == "file":
        return LocalFileTopicBroker(base_dir=stream_dir, clear_on_init=clear_on_init)
    if mode == "kafka":
        return KafkaTopicBroker(bootstrap_servers=kafka_bootstrap_servers)
    raise ValueError(f"Unsupported broker mode: {mode!r}. Expected 'memory', 'file', or 'kafka'.")
