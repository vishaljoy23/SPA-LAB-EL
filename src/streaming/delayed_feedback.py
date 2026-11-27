"""O(1) amortized delayed ground-truth feedback queue for realistic stream processing."""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass

from src.schemas import LabelEvent


@dataclass(order=True)
class _ScheduledLabel:
    release_step: int
    event_id: int
    true_label: float | int


class DelayedLabelQueue:
    """Buffers ground-truth labels y_t until stream step t >= ingest_step + delay."""

    def __init__(self, delay_steps: int = 0, jitter_std: int = 0, seed: int = 42) -> None:
        if delay_steps < 0:
            raise ValueError("delay_steps must be >= 0")
        self.delay_steps = delay_steps
        self.jitter_std = max(0, jitter_std)
        self._rng = random.Random(seed)
        self._heap: list[_ScheduledLabel] = []

    def enqueue(self, event_id: int, current_step: int, true_label: float | int) -> int:
        """Schedule a true label for future release and return its release_step."""
        if self.delay_steps == 0 and self.jitter_std == 0:
            release_step = current_step
        else:
            jitter = int(round(self._rng.gauss(0, self.jitter_std))) if self.jitter_std > 0 else 0
            effective_delay = max(0, self.delay_steps + jitter)
            release_step = current_step + effective_delay

        heapq.heappush(self._heap, _ScheduledLabel(release_step, event_id, true_label))
        return release_step

    def pop_ready(self, current_step: int) -> list[LabelEvent]:
        """Release all labels whose release_step <= current_step."""
        ready: list[LabelEvent] = []
        while self._heap and self._heap[0].release_step <= current_step:
            item = heapq.heappop(self._heap)
            ready.append(
                LabelEvent(
                    event_id=item.event_id,
                    true_label=item.true_label,
                    release_step=item.release_step,
                )
            )
        return ready

    def flush_all(self) -> list[LabelEvent]:
        """Drain any remaining buffered labels at end-of-stream."""
        remaining: list[LabelEvent] = []
        while self._heap:
            item = heapq.heappop(self._heap)
            remaining.append(
                LabelEvent(
                    event_id=item.event_id,
                    true_label=item.true_label,
                    release_step=item.release_step,
                )
            )
        return remaining

    def __len__(self) -> int:
        return len(self._heap)
