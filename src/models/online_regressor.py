"""Online Bagging Regressor using River incremental learners with epistemic uncertainty."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from river import linear_model, optim, preprocessing, tree

from src.models.base import OnlineUQModel


class OnlineEnsembleRegressor(OnlineUQModel):
    """True O(1) online ensemble regressor exposing ensemble mean and epistemic std.

    Maintains M incremental base regressors updated via Poisson(lambda=1) online bagging.
    Disagreement (standard deviation) across ensemble members provides epistemic uncertainty
    that directly feeds heteroscedastic Adaptive Conformal Inference (ACI).
    """

    def __init__(
        self,
        n_models: int = 7,
        base_learner: Literal["pa", "hat"] = "pa",
        bagging_lambda: float = 1.0,
        min_std: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.n_models = max(2, n_models)
        self.base_learner = base_learner
        self.bagging_lambda = bagging_lambda
        self.min_std = min_std
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._n_updates = 0
        self._last_reset_step = -1000
        self.members = [self._build_member(i) for i in range(self.n_models)]

    def _build_member(self, idx: int):
        if self.base_learner == "hat":
            return preprocessing.StandardScaler() | tree.HoeffdingAdaptiveTreeRegressor(
                grace_period=50,
                seed=self.seed + idx * 17,
            )
        # Fast O(d) incremental regressor with gradient clipping for numerical stability under scale shifts
        lr = 0.05 + 0.015 * (idx % 4)
        return preprocessing.StandardScaler() | linear_model.LinearRegression(
            optimizer=optim.Adam(lr=lr),
            l2=1e-3,
            clip_gradient=10.0,
        )

    def predict_with_uncertainty(self, x: dict[str, float | int | str]) -> dict[str, Any]:
        preds = np.empty(self.n_models, dtype=np.float64)
        for i, member in enumerate(self.members):
            val = member.predict_one(x)
            preds[i] = float(val) if val is not None and math.isfinite(float(val)) else 0.0

        mean_pred = float(np.mean(preds))
        epistemic_std = float(np.std(preds))
        # Floor epistemic std so normalized conformal scores stay numerically well-conditioned
        effective_sigma = max(epistemic_std, self.min_std)
        return {
            "y_hat": mean_pred,
            "epistemic_uncertainty": epistemic_std,
            "sigma": effective_sigma,
            "member_predictions": preds.tolist(),
        }

    def learn_one(self, x: dict[str, float | int | str], y: float | int) -> None:
        y_val = float(y)
        weights = self._rng.poisson(self.bagging_lambda, size=self.n_models)
        # Ensure at least one member updates even if all Poisson draws are 0
        if int(np.sum(weights)) == 0:
            weights[int(self._rng.integers(0, self.n_models))] = 1

        for member, k in zip(self.members, weights):
            for _ in range(int(k)):
                member.learn_one(x, y_val)
        self._n_updates += 1

    def reset_on_drift(self) -> None:
        """Replace a single ensemble member with a cooldown to prevent cascading cold-start shocks."""
        if (self._n_updates - self._last_reset_step) < 120:
            return
        self._last_reset_step = self._n_updates
        idx = self._n_updates % self.n_models
        self.members[idx] = self._build_member(idx + self._n_updates)
