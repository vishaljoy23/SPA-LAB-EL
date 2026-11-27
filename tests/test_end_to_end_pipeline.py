"""End-to-end streaming pipeline tests verifying coverage, latency SLA, and all 4 datasets."""

from __future__ import annotations

import pytest

from src.config import TOPIC_PREDICTIONS_SINK, PipelineConfig
from src.engine.prequential_worker import PrequentialEngine
from src.evaluation.metrics import summarize_run


@pytest.mark.parametrize(
    "dataset_name,task_type",
    [
        ("synthetic_regression_drift", "regression"),
        ("bike_sharing_demand", "regression"),
        ("synthetic_classification_sea", "classification"),
        ("elec2_price_shift", "classification"),
    ],
)
def test_end_to_end_all_datasets(dataset_name: str, task_type: str):
    cfg = PipelineConfig(
        task_type=task_type,
        dataset_name=dataset_name,
        n_samples=700,
        alpha_target=0.10,
        gamma=0.025,
        enable_drift_detector=True,
        enable_abstention=True,
    )
    engine = PrequentialEngine(cfg)
    records = engine.run_dataset()
    assert len(records) == 700
    assert engine.broker.count(TOPIC_PREDICTIONS_SINK) == 700

    summary = summarize_run(records, alpha_target=0.10, warmup=80)
    assert 0.80 <= summary["empirical_coverage"] <= 0.98
    assert summary["avg_interval_width"] > 0.0


def test_p99_latency_sla():
    cfg = PipelineConfig(
        task_type="regression",
        dataset_name="synthetic_regression_drift",
        n_samples=1000,
        n_ensemble_members=5,
        broker_mode="memory",
    )
    engine = PrequentialEngine(cfg)
    records = engine.run_dataset()
    summary = summarize_run(records, alpha_target=0.10)

    # Lab SLA: keep per-event processing under 5-10 ms
    assert summary["p99_latency_ms"] < 10.0, f"P99 latency {summary['p99_latency_ms']} ms exceeded 10 ms SLA"
    assert summary["p50_latency_ms"] < 5.0
