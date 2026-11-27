"""Tests proving Adaptive Conformal Inference (ACI) coverage recovery & sharpness under drift."""

from __future__ import annotations

import numpy as np

from src.uq.aci_classifier import AdaptiveConformalClassifier
from src.uq.aci_regressor import AdaptiveConformalRegressor


def test_aci_recovers_after_abrupt_drift():
    rng = np.random.default_rng(123)
    aci = AdaptiveConformalRegressor(alpha_target=0.10, gamma=0.03, window_size=200, static_alpha=False)
    static = AdaptiveConformalRegressor(alpha_target=0.10, gamma=0.0, window_size=200, static_alpha=True)

    aci_cov = []
    static_cov = []

    for t in range(1200):
        # Stationary regime for t < 500, then abrupt 3x variance + bias shift
        noise_std = 1.0 if t < 500 else 3.2
        bias = 0.0 if t < 500 else 2.5
        y_true = float(bias + rng.normal(0.0, noise_std))
        y_hat = 0.0
        sigma = 1.0

        lo_a, hi_a, _ = aci.predict_interval(y_hat, sigma)
        res_a = aci.update(y_true, y_hat, sigma, lo_a, hi_a)
        aci_cov.append(int(res_a["covered"]))

        lo_s, hi_s, _ = static.predict_interval(y_hat, sigma)
        res_s = static.update(y_true, y_hat, sigma, lo_s, hi_s)
        static_cov.append(int(res_s["covered"]))

    # Overall ACI coverage should stay close to 0.90 target
    overall_aci = float(np.mean(aci_cov[100:]))
    post_drift_aci = float(np.mean(aci_cov[550:900]))
    post_drift_static = float(np.mean(static_cov[550:900]))

    assert 0.86 <= overall_aci <= 0.94, f"Expected ACI coverage near 0.90, got {overall_aci:.3f}"
    assert post_drift_aci > post_drift_static, (
        f"ACI ({post_drift_aci:.3f}) should outperform static ({post_drift_static:.3f}) after drift"
    )


def test_interval_sharpness_and_adaptation():
    rng = np.random.default_rng(7)
    aci = AdaptiveConformalRegressor(alpha_target=0.10, gamma=0.025, window_size=150)

    widths = []
    for t in range(900):
        # Low noise -> High noise burst (300..550) -> Return to low noise
        std = 0.5 if (t < 300 or t >= 550) else 2.5
        y_true = float(rng.normal(0.0, std))
        lo, hi, w = aci.predict_interval(0.0, 1.0)
        aci.update(y_true, 0.0, 1.0, lo, hi)
        widths.append(w)

    pre_width = float(np.mean(widths[150:290]))
    shock_width = float(np.mean(widths[350:540]))
    recovery_width = float(np.mean(widths[750:890]))

    assert shock_width > pre_width * 2.0, "Interval must widen visibly during volatility shock"
    assert recovery_width < shock_width * 0.6, "Interval must tighten back down after returning to stability"


def test_aci_classification_aps_coverage():
    rng = np.random.default_rng(99)
    aci = AdaptiveConformalClassifier(alpha_target=0.10, gamma=0.025, window_size=150)
    covered_list = []

    for t in range(600):
        p1 = float(rng.uniform(0.55, 0.95)) if t < 300 else float(rng.uniform(0.35, 0.65))
        proba = {0: 1.0 - p1, 1: p1}
        y_true = 1 if rng.random() < p1 else 0
        pred_set, set_size = aci.predict_set(proba)
        assert set_size >= 1
        res = aci.update(y_true, proba, pred_set)
        covered_list.append(int(res["covered"]))

    cov = float(np.mean(covered_list[50:]))
    assert 0.85 <= cov <= 0.96, f"Expected APS ACI coverage near 0.90, got {cov:.3f}"
