"""Selective Prediction / Abstention Router for routing uncertain stream events."""

from __future__ import annotations

from collections import deque
from typing import Literal

import numpy as np

from src.schemas import AbstentionAlert


class SelectiveAbstentionRouter:
    """Evaluates per-event uncertainty against an adaptive or fixed threshold tau.

    When uncertainty exceeds tau_t, flags the event for abstention and produces an
    AbstentionAlert routed to the `low-confidence-alerts` Kafka/local topic instead of
    making a risky automated decision.
    """

    def __init__(
        self,
        max_abstention_rate: float = 0.15,
        window_size: int = 250,
        warmup_steps: int = 60,
        fixed_threshold: float | None = None,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self.max_abstention_rate = float(np.clip(max_abstention_rate, 0.01, 0.80))
        self.window_size = max(20, int(window_size))
        self.warmup_steps = max(10, int(warmup_steps))
        self.fixed_threshold = fixed_threshold
        self._uncertainty_history: deque[float] = deque(maxlen=self.window_size)
        self._seen = 0
        self.total_abstained = 0

    def current_threshold(self) -> float:
        """Compute current abstention threshold tau_t."""
        if self.fixed_threshold is not None:
            return float(self.fixed_threshold)
        if len(self._uncertainty_history) < self.warmup_steps:
            return float("inf")
        arr = np.fromiter(
            self._uncertainty_history,
            dtype=np.float64,
            count=len(self._uncertainty_history),
        )
        return float(np.quantile(arr, 1.0 - self.max_abstention_rate))

    def evaluate(
        self,
        event_id: int,
        timestamp_ns: int,
        task_type: Literal["regression", "classification"],
        y_hat: float | int,
        uncertainty_score: float,
        alpha_t: float,
        features: dict[str, float | int | str],
        in_drift_boost: bool = False,
    ) -> tuple[bool, float, AbstentionAlert | None]:
        """Decide whether to abstain on event_id and optionally build an AbstentionAlert."""
        self._seen += 1
        score = float(uncertainty_score)
        tau = self.current_threshold()

        # During active drift recovery, tighten threshold slightly to protect downstream systems
        effective_tau = tau * 0.92 if (in_drift_boost and np.isfinite(tau)) else tau

        abstained = False
        alert: AbstentionAlert | None = None
        if self.enabled and score > effective_tau:
            abstained = True
            self.total_abstained += 1
            reason = (
                "Drift-boosted uncertainty exceeded tau"
                if in_drift_boost
                else f"Uncertainty ({score:.3f}) > threshold tau ({effective_tau:.3f})"
            )
            numeric_summary = {
                k: round(float(v), 4)
                for k, v in list(features.items())[:5]
                if isinstance(v, (int, float))
            }
            alert = AbstentionAlert(
                event_id=event_id,
                timestamp_ns=timestamp_ns,
                task_type=task_type,
                y_hat=y_hat,
                uncertainty_score=score,
                threshold_tau=float(effective_tau),
                alpha_t=float(alpha_t),
                reason=reason,
                features_summary=numeric_summary,
            )

        self._uncertainty_history.append(score)
        return abstained, float(effective_tau), alert
