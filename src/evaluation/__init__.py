"""Evaluation metrics and automated lab benchmark runner."""

from src.evaluation.metrics import (
    compute_risk_coverage_curve,
    summarize_run,
)

__all__ = ["compute_risk_coverage_curve", "summarize_run"]
