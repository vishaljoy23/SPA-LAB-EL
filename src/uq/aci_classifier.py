"""Adaptive Conformal Inference (ACI) with Adaptive Prediction Sets (APS) for classification."""

from __future__ import annotations

from collections import deque

import numpy as np


class AdaptiveConformalClassifier:
    """Online Adaptive Prediction Sets (APS) wrapped in Gibbs & Candes ACI.

    For each incoming x_t with class probabilities P(y | x_t):
      - Ranks classes in descending probability order.
      - Includes top classes until cumulative probability >= conformal quantile q_t.
    Upon observing true label y_t:
      - Computes APS non-conformity score = cumulative probability mass up to rank(y_t).
      - Updates alpha_{t+1} = clip(alpha_t + gamma_eff * (alpha_target - err_t), 0.001, 0.999).
    """

    def __init__(
        self,
        alpha_target: float = 0.10,
        gamma: float = 0.02,
        window_size: int = 250,
        static_alpha: bool = False,
    ) -> None:
        self.alpha_target = float(alpha_target)
        self.alpha_t = float(alpha_target)
        self.gamma = float(gamma)
        self.window_size = max(20, int(window_size))
        self.static_alpha = bool(static_alpha)
        self._scores: deque[float] = deque(maxlen=self.window_size)

    def current_quantile(self) -> float:
        if len(self._scores) < 10:
            return float(np.clip(1.0 - self.alpha_t, 0.5, 0.999))
        arr = np.fromiter(self._scores, dtype=np.float64, count=len(self._scores))
        n = len(arr)
        q_level = float(np.clip(1.0 - self.alpha_t, 0.0, 1.0))
        corrected_q = min(1.0, ((n + 1) * q_level) / n)
        return float(np.quantile(arr, corrected_q))

    def predict_set(self, proba: dict[int, float]) -> tuple[list[int], int]:
        """Return conformal prediction set C_t(x_t) and its set size |C_t(x_t)|."""
        ranked = sorted(proba.items(), key=lambda kv: kv[1], reverse=True)
        q_t = self.current_quantile()

        # If alpha_t is extremely small during drift, return full label set to guarantee coverage
        if self.alpha_t <= 0.015:
            pred_set = [int(c) for c, _ in ranked]
            return pred_set, len(pred_set)

        pred_set: list[int] = []
        cum_prob = 0.0
        for cls_label, prob in ranked:
            pred_set.append(int(cls_label))
            cum_prob += float(prob)
            if cum_prob >= q_t:
                break

        return pred_set, len(pred_set)

    def update(
        self,
        y_true: int,
        proba: dict[int, float],
        prediction_set: list[int],
        gamma_multiplier: float = 1.0,
    ) -> dict[str, float | bool]:
        """Update APS non-conformity buffer and adaptive miscoverage rate alpha_t."""
        y_int = int(y_true)
        covered = y_int in prediction_set
        err_t = 0.0 if covered else 1.0

        # Compute APS non-conformity score (cumulative probability up to true class)
        ranked = sorted(proba.items(), key=lambda kv: kv[1], reverse=True)
        cum_prob = 0.0
        for cls_label, prob in ranked:
            cum_prob += float(prob)
            if int(cls_label) == y_int:
                break
        self._scores.append(float(cum_prob))

        if not self.static_alpha:
            gamma_eff = self.gamma * max(1.0, float(gamma_multiplier))
            self.alpha_t = float(
                np.clip(self.alpha_t + gamma_eff * (self.alpha_target - err_t), 0.001, 0.999)
            )

        return {
            "covered": covered,
            "err_t": err_t,
            "score": float(cum_prob),
            "alpha_t": self.alpha_t,
        }
