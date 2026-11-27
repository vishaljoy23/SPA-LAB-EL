"""Tests for selective abstention routing, Risk-Coverage improvement, and delayed labels."""

from __future__ import annotations

from src.config import TOPIC_LOW_CONFIDENCE_ALERTS, PipelineConfig
from src.engine.prequential_worker import PrequentialEngine
from src.evaluation.metrics import compute_risk_coverage_curve
from src.streaming.delayed_feedback import DelayedLabelQueue


def test_delayed_label_feedback_queue_exact_release():
    q = DelayedLabelQueue(delay_steps=10, jitter_std=0)
    for t in range(1, 25):
        q.enqueue(event_id=t, current_step=t, true_label=float(t * 2))
        ready = q.pop_ready(current_step=t)
        if t <= 10:
            assert ready == []
        else:
            assert len(ready) == 1
            assert ready[0].event_id == t - 10

    rem = q.flush_all()
    assert len(rem) == 10


def test_delayed_label_feedback_loop():
    cfg = PipelineConfig(
        task_type="regression",
        dataset_name="synthetic_regression_drift",
        n_samples=500,
        label_delay_steps=25,
        enable_drift_detector=True,
    )
    engine = PrequentialEngine(cfg)
    records = engine.run_dataset()
    assert len(records) == 500
    assert any(r.label_delay_observed == 25 for r in records)


def test_risk_coverage_monotonic_improvement():
    cfg = PipelineConfig(
        task_type="regression",
        dataset_name="synthetic_regression_drift",
        n_samples=1200,
        enable_abstention=True,
        max_abstention_rate=0.15,
    )
    engine = PrequentialEngine(cfg)
    records = engine.run_dataset()

    alerts = engine.broker.read_all(TOPIC_LOW_CONFIDENCE_ALERTS)
    assert len(alerts) > 50, "Expected high-uncertainty events routed to low-confidence-alerts"

    rc = compute_risk_coverage_curve(records, warmup=100)
    risk_0 = float(rc.loc[rc["abstention_rate"] == 0.0, "risk"].iloc[0])
    risk_15 = float(rc.loc[rc["abstention_rate"] == 0.15, "risk"].iloc[0])
    risk_30 = float(rc.loc[rc["abstention_rate"] == 0.30, "risk"].iloc[0])

    assert risk_15 < risk_0, f"Rejecting top 15% uncertain events must reduce error ({risk_15:.3f} vs {risk_0:.3f})"
    assert risk_30 <= risk_15
