"""Stream producer publishing feature events and delayed ground-truth labels to broker topics."""

from __future__ import annotations

import time
from typing import Iterable, Literal

from src.config import TOPIC_DELAYED_LABELS, TOPIC_RAW_EVENTS
from src.schemas import FeatureEvent
from src.streaming.broker import StreamBroker
from src.streaming.delayed_feedback import DelayedLabelQueue


class StreamProducer:
    """Publishes (x_t) to `raw-events` and releases delayed (y_t) to `delayed-labels`."""

    def __init__(
        self,
        broker: StreamBroker,
        task_type: Literal["regression", "classification"],
        delay_steps: int = 0,
        delay_jitter: int = 0,
        seed: int = 42,
    ) -> None:
        self.broker = broker
        self.task_type = task_type
        self.delay_queue = DelayedLabelQueue(
            delay_steps=delay_steps,
            jitter_std=delay_jitter,
            seed=seed,
        )
        self._step = 0

    def emit_one(
        self,
        features: dict[str, float | int | str],
        true_label: float | int,
        is_injected_drift: bool = False,
        drift_label: str = "",
    ) -> int:
        """Emit one event to raw-events and release any mature labels to delayed-labels."""
        self._step += 1
        event_id = self._step

        event = FeatureEvent(
            event_id=event_id,
            timestamp_ns=time.perf_counter_ns(),
            task_type=self.task_type,
            features=features,
            is_injected_drift=is_injected_drift,
            drift_label=drift_label,
        )
        self.broker.publish(TOPIC_RAW_EVENTS, event.to_dict())

        # Schedule label y_t with configured delay D
        self.delay_queue.enqueue(event_id=event_id, current_step=self._step, true_label=true_label)
        for label_event in self.delay_queue.pop_ready(current_step=self._step):
            self.broker.publish(TOPIC_DELAYED_LABELS, label_event.to_dict())

        return event_id

    def flush_delayed_labels(self) -> int:
        """Flush all remaining labels in the delay queue at end-of-stream."""
        flushed = self.delay_queue.flush_all()
        for label_event in flushed:
            self.broker.publish(TOPIC_DELAYED_LABELS, label_event.to_dict())
        return len(flushed)

    def stream_dataset(
        self,
        dataset: Iterable[tuple[dict[str, float | int | str], float | int, bool, str]],
        sleep_ms: float = 0.0,
    ) -> int:
        """Stream an entire dataset through the broker."""
        count = 0
        for features, y_true, is_drift, drift_label in dataset:
            self.emit_one(features, y_true, is_injected_drift=is_drift, drift_label=drift_label)
            count += 1
            if sleep_ms > 0:
                time.sleep(sleep_ms / 1000.0)
        self.flush_delayed_labels()
        return count
