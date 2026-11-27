"""Automated Lab Report Benchmark Runner comparing Static Conformal vs ACI + ADWIN."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import PipelineConfig
from src.engine.prequential_worker import PrequentialEngine
from src.evaluation.metrics import compute_risk_coverage_curve, summarize_run


def run_all_benchmarks(n_samples: int = 2500, output_dir: Path | str = "reports") -> pd.DataFrame:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    experiments = [
        # 1. Synthetic Regression Drift: Static vs ACI vs ACI+ADWIN
        ("Synthetic Reg (Static Conformal)", PipelineConfig(
            task_type="regression", dataset_name="synthetic_regression_drift",
            n_samples=n_samples, static_conformal=True, enable_drift_detector=False,
        )),
        ("Synthetic Reg (ACI)", PipelineConfig(
            task_type="regression", dataset_name="synthetic_regression_drift",
            n_samples=n_samples, static_conformal=False, enable_drift_detector=False,
        )),
        ("Synthetic Reg (ACI + ADWIN)", PipelineConfig(
            task_type="regression", dataset_name="synthetic_regression_drift",
            n_samples=n_samples, static_conformal=False, enable_drift_detector=True,
        )),
        # 2. Delayed Feedback Sensitivity (D = 50 steps)
        ("Synthetic Reg (ACI + Delay D=50)", PipelineConfig(
            task_type="regression", dataset_name="synthetic_regression_drift",
            n_samples=n_samples, static_conformal=False, enable_drift_detector=True,
            label_delay_steps=50,
        )),
        # 3. Real-World Bike Sharing Demand
        ("Bike Sharing (Static Conformal)", PipelineConfig(
            task_type="regression", dataset_name="bike_sharing_demand",
            n_samples=n_samples, static_conformal=True, enable_drift_detector=False,
        )),
        ("Bike Sharing (ACI + ADWIN)", PipelineConfig(
            task_type="regression", dataset_name="bike_sharing_demand",
            n_samples=n_samples, static_conformal=False, enable_drift_detector=True,
        )),
        # 4. Synthetic Classification (SEA)
        ("SEA Drift (ACI + Leveraging Bagging)", PipelineConfig(
            task_type="classification", dataset_name="synthetic_classification_sea",
            n_samples=n_samples, static_conformal=False, enable_drift_detector=True,
        )),
        # 5. Real-World Elec2 Price Shift
        ("Elec2 Price Shift (ACI + ADWIN)", PipelineConfig(
            task_type="classification", dataset_name="elec2_price_shift",
            n_samples=n_samples, static_conformal=False, enable_drift_detector=True,
        )),
    ]

    summary_rows = []
    rc_curves = []

    for label, cfg in experiments:
        engine = PrequentialEngine(cfg)
        records = engine.run_dataset()
        metrics = summarize_run(records, alpha_target=cfg.alpha_target)
        metrics["experiment"] = label
        metrics["dataset"] = cfg.dataset_name
        metrics["task"] = cfg.task_type
        summary_rows.append(metrics)

        rc = compute_risk_coverage_curve(records)
        rc["experiment"] = label
        rc_curves.append(rc)

    summary_df = pd.DataFrame(summary_rows)
    cols = [
        "experiment", "task", "target_coverage", "empirical_coverage",
        "post_drift_coverage", "avg_interval_width", "mean_error",
        "accepted_error", "online_error_reduction_pct", "rc_error_reduction_at_15pct",
        "drift_alerts_fired", "p50_latency_ms", "p99_latency_ms", "throughput_eps",
    ]
    summary_df = summary_df[cols]
    summary_df.to_csv(out_path / "benchmark_summary.csv", index=False)

    rc_all = pd.concat(rc_curves, ignore_index=True)
    rc_all.to_csv(out_path / "risk_coverage_curves.csv", index=False)

    md_lines = [
        "# Uncertainty-Aware Online Learning — Lab Benchmark Results",
        "",
        f"Evaluated on `{n_samples}` streaming events per scenario (Target Coverage $1 - \\alpha = 0.90$).",
        "",
        "| Experiment | Task | Target Cov | Empirical Cov | Post-Drift Cov | Avg Width/Size | Mean Err | Accepted Err | Err Drop (15% Abstain) | Drift Alerts | P99 Latency (ms) | Throughput (ev/s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in summary_df.iterrows():
        md_lines.append(
            f"| {row['experiment']} | {row['task']} | {row['target_coverage']:.2f} | "
            f"**{row['empirical_coverage']:.3f}** | {row['post_drift_coverage']:.3f} | "
            f"{row['avg_interval_width']:.2f} | {row['mean_error']:.3f} | "
            f"{row['accepted_error']:.3f} | {row['rc_error_reduction_at_15pct']:.1f}% | "
            f"{int(row['drift_alerts_fired'])} | {row['p99_latency_ms']:.2f} | {row['throughput_eps']:.0f} |"
        )

    (out_path / "benchmark_results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Uncertainty-Aware Online Learning benchmarks.")
    parser.add_argument("--n-samples", type=int, default=2000, help="Number of stream samples per experiment.")
    parser.add_argument("--quick", action="store_true", help="Run a fast 800-sample smoke benchmark.")
    parser.add_argument("--output-dir", type=str, default="reports", help="Directory for CSV & Markdown outputs.")
    args = parser.parse_args()

    n = 800 if args.quick else args.n_samples
    df = run_all_benchmarks(n_samples=n, output_dir=args.output_dir)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
