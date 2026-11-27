"""Tests for typed event schemas and dual-mode streaming brokers."""

from __future__ import annotations

import time
from pathlib import Path

from src.config import TOPIC_LOW_CONFIDENCE_ALERTS, TOPIC_RAW_EVENTS
from src.schemas import AbstentionAlert, FeatureEvent, LabelEvent, PredictionRecord
from src.streaming.broker import InMemoryTopicBroker, LocalFileTopicBroker


def test_schema_round_trip():
    fe = FeatureEvent(event_id=1, timestamp_ns=123456, task_type="regression", features={"x0": 1.5})
    assert FeatureEvent.from_dict(fe.to_dict()) == fe

    le = LabelEvent(event_id=1, true_label=3.14, release_step=11)
    assert LabelEvent.from_dict(le.to_dict()) == le

    pr = PredictionRecord(event_id=1, task_type="regression", y_hat=3.0, lower_bound=2.0, upper_bound=4.0)
    assert PredictionRecord.from_dict(pr.to_dict()).event_id == 1

    alert = AbstentionAlert(
        event_id=1,
        timestamp_ns=123456,
        task_type="regression",
        y_hat=3.0,
        uncertainty_score=4.2,
        threshold_tau=2.5,
        alpha_t=0.08,
        reason="High uncertainty",
    )
    assert AbstentionAlert.from_dict(alert.to_dict()) == alert


def test_in_memory_broker_pubsub_and_latency():
    broker = InMemoryTopicBroker()
    t0 = time.perf_counter_ns()
    for i in range(100):
        broker.publish(TOPIC_RAW_EVENTS, {"event_id": i})
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    assert elapsed_ms < 50.0
    assert broker.count(TOPIC_RAW_EVENTS) == 100

    batch1 = broker.consume(TOPIC_RAW_EVENTS, max_messages=40)
    batch2 = broker.consume(TOPIC_RAW_EVENTS)
    assert len(batch1) == 40
    assert len(batch2) == 60
    assert broker.consume(TOPIC_RAW_EVENTS) == []


def test_local_file_broker_persistence(tmp_path: Path):
    broker = LocalFileTopicBroker(base_dir=tmp_path, clear_on_init=True)
    broker.publish(TOPIC_LOW_CONFIDENCE_ALERTS, {"event_id": 7, "reason": "spike"})
    broker.publish(TOPIC_LOW_CONFIDENCE_ALERTS, {"event_id": 8, "reason": "drift"})

    assert broker.count(TOPIC_LOW_CONFIDENCE_ALERTS) == 2
    msgs = broker.consume(TOPIC_LOW_CONFIDENCE_ALERTS, max_messages=1)
    assert len(msgs) == 1 and msgs[0]["event_id"] == 7

    rest = broker.consume(TOPIC_LOW_CONFIDENCE_ALERTS)
    assert len(rest) == 1 and rest[0]["event_id"] == 8
    assert len(broker.read_all(TOPIC_LOW_CONFIDENCE_ALERTS)) == 2
