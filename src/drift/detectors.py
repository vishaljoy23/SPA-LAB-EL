"""ADWIN and Page-Hinkley concept drift monitors with ACI fast-adaptation hooks."""

from __future__ import annotations

from collections import deque

from river import drift

from src.schemas import DriftAlert


class DriftMonitor:
    """Monitors streaming error signals using River ADWIN and Page-Hinkley detectors."""

    def __init__(
        self,
        adwin_delta: float = 0.002,
        ph_threshold: float = 35.0,
        boost_steps: int = 50,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self.adwin_delta = adwin_delta
        self.boost_steps = boost_steps
        self._adwin = drift.ADWIN(delta=adwin_delta)
        self._page_hinkley = drift.PageHinkley(min_instances=40, delta=0.005, threshold=ph_threshold)
        self._recent_errors: deque[float] = deque(maxlen=100)
        self._boost_remaining = 0
        self.total_drifts = 0

    @property
    def is_in_boost_window(self) -> bool:
        return self._boost_remaining > 0

    def update(self, error_value: float, event_id: int, alpha_t: float) -> DriftAlert | None:
        """Feed latest error/loss value into ADWIN & Page-Hinkley; return DriftAlert on trigger."""
        if not self.enabled:
            return None

        if self._boost_remaining > 0:
            self._boost_remaining -= 1

        prev_mean = (
            sum(self._recent_errors) / len(self._recent_errors)
            if self._recent_errors
            else error_value
        )
        self._recent_errors.append(float(error_value))

        self._adwin.update(float(error_value))
        self._page_hinkley.update(float(error_value))

        triggered_by = None
        if self._adwin.drift_detected:
            triggered_by = "ADWIN"
        elif self._page_hinkley.drift_detected:
            triggered_by = "PageHinkley"

        if triggered_by is not None:
            self.total_drifts += 1
            self._boost_remaining = self.boost_steps
            post_window = list(self._recent_errors)[-20:]
            post_mean = sum(post_window) / len(post_window)
            return DriftAlert(
                event_id=event_id,
                detector_name=triggered_by,
                error_metric_before=float(prev_mean),
                error_metric_after=float(post_mean),
                alpha_t_at_drift=float(alpha_t),
            )
        return None
