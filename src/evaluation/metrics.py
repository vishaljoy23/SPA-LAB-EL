"""Quantitative evaluation metrics for Uncertainty-Aware Online Learning lab reports."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.schemas import PredictionRecord


def records_to_dataframe(records: list[PredictionRecord]) -> pd.DataFrame:
    """Convert PredictionRecord list into an analysis DataFrame sorted by event_id."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame([r.to_dict() for r in records])
    df = df.sort_values("event_id").reset_index(drop=True)
    return df


def compute_risk_coverage_curve(
    records: list[PredictionRecord],
    abstention_rates: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40),
    warmup: int = 100,
) -> pd.DataFrame:
    """Compute Risk (MAE / Error Rate) vs. Coverage (1 - abstention_rate) by rejecting most uncertain events."""
    df = records_to_dataframe(records)
    if df.empty or len(df) <= warmup:
        return pd.DataFrame(columns=["abstention_rate", "coverage_fraction", "risk", "n_retained"])

    eval_df = df.iloc[warmup:].dropna(subset=["error"]).copy()
    if eval_df.empty:
        return pd.DataFrame(columns=["abstention_rate", "coverage_fraction", "risk", "n_retained"])

    # Rank events by uncertainty score (interval width for regression, entropy for classification)
    uncertainty_col = (
        "interval_width"
        if eval_df["task_type"].iloc[0] == "regression"
        else "epistemic_uncertainty"
    )
    eval_df = eval_df.sort_values(uncertainty_col, ascending=True).reset_index(drop=True)
    n_total = len(eval_df)

    rows: list[dict[str, float | int]] = []
    for rate in abstention_rates:
        n_keep = max(1, int(round(n_total * (1.0 - rate))))
        retained = eval_df.iloc[:n_keep]
        risk = float(retained["error"].mean())
        rows.append(
            {
                "abstention_rate": float(rate),
                "coverage_fraction": float(1.0 - rate),
                "risk": risk,
                "n_retained": n_keep,
            }
        )
    return pd.DataFrame(rows)


def summarize_run(
    records: list[PredictionRecord],
    alpha_target: float = 0.10,
    warmup: int = 100,
) -> dict[str, Any]:
    """Compute all 4 lab rubric metrics for a streaming run."""
    df = records_to_dataframe(records)
    if df.empty:
        return {}

    eval_df = df.iloc[warmup:] if len(df) > warmup else df
    eval_df = eval_df.dropna(subset=["covered", "error"])
    if eval_df.empty:
        return {}

    target_coverage = 1.0 - alpha_target
    empirical_coverage = float(eval_df["covered"].astype(float).mean())
    coverage_gap = empirical_coverage - target_coverage
    avg_width = float(eval_df["interval_width"].mean())
    mean_error = float(eval_df["error"].mean())

    # Selective prediction impact (error on non-abstained vs all events)
    accepted = eval_df[~eval_df["abstained"]]
    abstained = eval_df[eval_df["abstained"]]
    accepted_error = float(accepted["error"].mean()) if not accepted.empty else mean_error
    abstained_error = float(abstained["error"].mean()) if not abstained.empty else 0.0
    abstention_rate = float(eval_df["abstained"].mean())
    error_reduction_pct = (
        100.0 * (mean_error - accepted_error) / mean_error if mean_error > 1e-12 else 0.0
    )

    # Risk-Coverage curve at 15% abstention
    rc_df = compute_risk_coverage_curve(records, warmup=warmup)
    risk_at_0 = float(rc_df.loc[rc_df["abstention_rate"] == 0.0, "risk"].iloc[0]) if not rc_df.empty else mean_error
    risk_at_15 = float(rc_df.loc[rc_df["abstention_rate"] == 0.15, "risk"].iloc[0]) if not rc_df.empty else accepted_error
    rc_reduction_15_pct = (
        100.0 * (risk_at_0 - risk_at_15) / risk_at_0 if risk_at_0 > 1e-12 else 0.0
    )

    # Latency & Throughput
    latencies = df["latency_ms"].to_numpy(dtype=np.float64)
    p50_ms = float(np.percentile(latencies, 50))
    p95_ms = float(np.percentile(latencies, 95))
    p99_ms = float(np.percentile(latencies, 99))
    total_time_s = float(np.sum(latencies)) / 1000.0
    throughput_eps = float(len(df) / total_time_s) if total_time_s > 1e-9 else 0.0

    # Post-drift coverage (200 steps after each injected drift point)
    drift_indices = df.index[df["is_injected_drift"]].tolist()
    post_drift_cov = empirical_coverage
    if drift_indices:
        slices = [df.iloc[idx : min(len(df), idx + 200)] for idx in drift_indices]
        post_df = pd.concat(slices, ignore_index=True).dropna(subset=["covered"])
        if not post_df.empty:
            post_drift_cov = float(post_df["covered"].astype(float).mean())

    return {
        "n_events": int(len(df)),
        "target_coverage": round(target_coverage, 4),
        "empirical_coverage": round(empirical_coverage, 4),
        "post_drift_coverage": round(post_drift_cov, 4),
        "coverage_gap": round(coverage_gap, 4),
        "avg_interval_width": round(avg_width, 4),
        "mean_error": round(mean_error, 4),
        "accepted_error": round(accepted_error, 4),
        "abstained_error": round(abstained_error, 4),
        "abstention_rate": round(abstention_rate, 4),
        "online_error_reduction_pct": round(error_reduction_pct, 2),
        "rc_error_reduction_at_15pct": round(rc_reduction_15_pct, 2),
        "drift_alerts_fired": int(df["drift_detected"].sum()),
        "p50_latency_ms": round(p50_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "p99_latency_ms": round(p99_ms, 3),
        "throughput_eps": round(throughput_eps, 1),
    }
