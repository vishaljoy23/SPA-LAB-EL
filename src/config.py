"""Global configuration dataclasses and topic constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

# Canonical Kafka / Local Broker topic names
TOPIC_RAW_EVENTS = "raw-events"
TOPIC_DELAYED_LABELS = "delayed-labels"
TOPIC_PREDICTIONS_SINK = "predictions-sink"
TOPIC_LOW_CONFIDENCE_ALERTS = "low-confidence-alerts"
TOPIC_DRIFT_EVENTS = "drift-events"

ALL_TOPICS = (
    TOPIC_RAW_EVENTS,
    TOPIC_DELAYED_LABELS,
    TOPIC_PREDICTIONS_SINK,
    TOPIC_LOW_CONFIDENCE_ALERTS,
    TOPIC_DRIFT_EVENTS,
)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the Uncertainty-Aware Online Learning streaming pipeline."""

    # Task & Dataset
    task_type: Literal["regression", "classification"] = "regression"
    dataset_name: str = "synthetic_regression_drift"
    n_samples: int = 3000
    seed: int = 42

    # Broker
    broker_mode: Literal["memory", "file", "kafka"] = "memory"
    stream_dir: Path = field(default_factory=lambda: Path("data/streams"))
    kafka_bootstrap_servers: str = "localhost:19092"

    # Online Ensemble Model
    n_ensemble_members: int = 7
    base_learner: Literal["hat", "pa", "hoeffding"] = "pa"
    leveraging_lambda: float = 6.0

    # Adaptive Conformal Inference (ACI)
    alpha_target: float = 0.10  # Target 90% empirical coverage (1 - alpha)
    gamma: float = 0.02         # ACI step size
    calibration_window: int = 250
    static_conformal: bool = False  # True -> fixed alpha baseline for comparison

    # Drift Detection & Fast Adaptation
    enable_drift_detector: bool = True
    adwin_delta: float = 0.002
    drift_gamma_multiplier: float = 3.0
    drift_boost_steps: int = 50

    # Selective Prediction (Abstention)
    enable_abstention: bool = True
    max_abstention_rate: float = 0.15
    abstention_window: int = 250
    abstention_warmup: int = 60
    fixed_abstention_threshold: float | None = None

    # Delayed Ground-Truth Feedback
    label_delay_steps: int = 0
    label_delay_jitter: int = 0

    # Evaluation
    rolling_window: int = 200
