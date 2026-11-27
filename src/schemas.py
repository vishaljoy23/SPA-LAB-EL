"""Typed, JSON-serializable event schemas for all streaming topics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class FeatureEvent:
    """Published to `raw-events` when a new stream sample x_t arrives."""

    event_id: int
    timestamp_ns: int
    task_type: Literal["regression", "classification"]
    features: dict[str, float | int | str]
    is_injected_drift: bool = False
    drift_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureEvent":
        return cls(**data)


@dataclass(frozen=True)
class LabelEvent:
    """Published to `delayed-labels` once true label y_t becomes observable."""

    event_id: int
    true_label: float | int
    release_step: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LabelEvent":
        return cls(**data)


@dataclass
class PredictionRecord:
    """Published to `predictions-sink` for monitoring, evaluation, and dashboarding."""

    event_id: int
    task_type: Literal["regression", "classification"]
    y_hat: float | int
    y_true: float | int | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    prediction_set: list[int] | None = None
    interval_width: float = 0.0
    epistemic_uncertainty: float = 0.0
    alpha_t: float = 0.10
    covered: bool | None = None
    abstained: bool = False
    drift_detected: bool = False
    is_injected_drift: bool = False
    latency_ms: float = 0.0
    error: float | None = None
    label_delay_observed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PredictionRecord":
        return cls(**data)


@dataclass(frozen=True)
class AbstentionAlert:
    """Published to `low-confidence-alerts` when uncertainty exceeds threshold tau."""

    event_id: int
    timestamp_ns: int
    task_type: Literal["regression", "classification"]
    y_hat: float | int
    uncertainty_score: float
    threshold_tau: float
    alpha_t: float
    reason: str
    features_summary: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AbstentionAlert":
        return cls(**data)


@dataclass(frozen=True)
class DriftAlert:
    """Published to `drift-events` when ADWIN or Page-Hinkley detects concept drift."""

    event_id: int
    detector_name: str
    error_metric_before: float
    error_metric_after: float
    alpha_t_at_drift: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DriftAlert":
        return cls(**data)
