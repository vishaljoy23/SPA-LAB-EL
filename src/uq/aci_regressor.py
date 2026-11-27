"""Adaptive Conformal Inference (ACI) for online regression with dynamic coverage guarantees."""

from __future__ import annotations

from collections import deque

import numpy as np


class AdaptiveConformalRegressor:
    """Gibbs & Candes (2021) Adaptive Conformal Inference wrapper for online regression.

    Maintains a bounded rolling window W of locally-weighted non-conformity scores:
        s_t = |y_t - y_hat_t| / max(sigma_t, eps)
    and adapts the miscoverage rate alpha_t online via:
        alpha_{t+1} = clip(alpha_t + gamma_eff * (alpha_target - err_t), 0.001, 0.999)
    where err_t = 1{y_t not in C_t(x_t)}.

    Setting `static_alpha=True` disables alpha_t adaptation to serve as the Naive Static
    Conformal baseline for lab experiments.
    """

    def __init__(
        self,
        alpha_target: float = 0.10,
        gamma: float = 0.02,
        window_size: int = 250,
        static_alpha: bool = False,
        eps: float = 1e-3,
    ) -> None:
        self.alpha_target = float(alpha_target)
        self.alpha_t = float(alpha_target)
        self.gamma = float(gamma)
        self.window_size = max(20, int(window_size))
        self.static_alpha = bool(static_alpha)
        self.eps = float(eps)

        self._scores: deque[float] = deque(maxlen=self.window_size)
        self._initial_quantile = 2.0

    def current_quantile(self) -> float:
        """Compute conformal quantile Q_{1 - alpha_t} from the bounded calibration buffer."""
        if len(self._scores) < 10:
            return self._initial_quantile

        arr = np.fromiter(self._scores, dtype=np.float64, count=len(self._scores))
        q_level = float(np.clip(1.0 - self.alpha_t, 0.0, 1.0))

        # Finite-sample conformal correction: ceil((n + 1)(1 - alpha_t)) / n
        n = len(arr)
        corrected_q = min(1.0, ((n + 1) * q_level) / n)
        base_q = float(np.quantile(arr, corrected_q))

        # When alpha_t drops below the finite-sample floor during severe drift,
        # scale smoothly above max residual so coverage recovers immediately.
        if self.alpha_t < (1.0 / (n + 1)):
            deficit_ratio = (1.0 / (n + 1) - self.alpha_t) / (1.0 / (n + 1))
            base_q *= 1.0 + 0.75 * deficit_ratio

        return max(base_q, self.eps)

    def predict_interval(self, y_hat: float, sigma: float) -> tuple[float, float, float]:
        """Construct prediction interval C_t(x_t) = [lower, upper] and return (lower, upper, width)."""
        scale = max(float(sigma), self.eps)
        radius = self.current_quantile() * scale
        lower = float(y_hat - radius)
        upper = float(y_hat + radius)
        width = float(upper - lower)
        return lower, upper, width

    def update(
        self,
        y_true: float,
        y_hat: float,
        sigma: float,
        lower: float,
        upper: float,
        gamma_multiplier: float = 1.0,
    ) -> dict[str, float | bool]:
        """Observe ground-truth y_t, check coverage, update calibration window and alpha_t."""
        covered = bool(lower <= y_true <= upper)
        err_t = 0.0 if covered else 1.0

        score = abs(float(y_true) - float(y_hat)) / max(float(sigma), self.eps)
        self._scores.append(score)

        if not self.static_alpha:
            gamma_eff = self.gamma * max(1.0, float(gamma_multiplier))
            self.alpha_t = float(
                np.clip(self.alpha_t + gamma_eff * (self.alpha_target - err_t), 0.001, 0.999)
            )

        return {
            "covered": covered,
            "err_t": err_t,
            "score": score,
            "alpha_t": self.alpha_t,
        }
