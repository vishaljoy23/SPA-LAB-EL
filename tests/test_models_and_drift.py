"""Tests for O(1) online ensemble learners and ADWIN concept drift detection."""

from __future__ import annotations

import numpy as np

from src.drift.detectors import DriftMonitor
from src.models.online_classifier import OnlineLeveragingBaggingClassifier
from src.models.online_regressor import OnlineEnsembleRegressor


def test_o1_incremental_update():
    reg = OnlineEnsembleRegressor(n_models=5, base_learner="pa", seed=42)
    rng = np.random.default_rng(42)

    errors_early = []
    errors_late = []
    for t in range(300):
        x = {f"x{i}": float(rng.uniform(-1, 1)) for i in range(4)}
        y = 3.0 * x["x0"] - 2.0 * x["x1"] + 0.5
        out = reg.predict_with_uncertainty(x)
        err = abs(y - out["y_hat"])
        if 10 <= t < 50:
            errors_early.append(err)
        elif t >= 220:
            errors_late.append(err)
        assert out["sigma"] > 0.0
        reg.learn_one(x, y)

    assert np.mean(errors_late) < np.mean(errors_early) * 0.5


def test_online_classifier_entropy_and_learning():
    clf = OnlineLeveragingBaggingClassifier(n_models=5, leveraging_lambda=4.0, seed=42)
    rng = np.random.default_rng(42)

    correct_late = []
    for t in range(250):
        x = {"x0": float(rng.uniform(0, 10)), "x1": float(rng.uniform(0, 10))}
        y = 1 if (x["x0"] + x["x1"]) > 10.0 else 0
        out = clf.predict_with_uncertainty(x)
        assert 0.0 <= out["predictive_entropy"] <= 1.0
        assert out["epistemic_uncertainty"] >= 0.0
        if t >= 150:
            correct_late.append(int(out["y_hat"] == y))
        clf.learn_one(x, y)

    assert float(np.mean(correct_late)) > 0.70


def test_adwin_drift_monitor_detects_shift():
    monitor = DriftMonitor(adwin_delta=0.002, boost_steps=40, enabled=True)
    rng = np.random.default_rng(7)
    detected_steps = []

    for t in range(1, 500):
        err = float(rng.normal(0.2, 0.05)) if t < 250 else float(rng.normal(2.5, 0.2))
        alert = monitor.update(error_value=max(0.0, err), event_id=t, alpha_t=0.10)
        if alert is not None:
            detected_steps.append(t)

    assert len(detected_steps) >= 1, "DriftMonitor should detect the abrupt error jump at t=250"
    first_post_shift = [s for s in detected_steps if s >= 250]
    assert first_post_shift and first_post_shift[0] <= 310
