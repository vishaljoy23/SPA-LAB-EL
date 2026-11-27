"""Online Leveraging Bagging Classifier (Hoeffding Trees) with entropy & epistemic disagreement."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from river import drift, tree

from src.models.base import OnlineUQModel


def _shannon_entropy(probs: dict[int, float]) -> float:
    entropy = 0.0
    for p in probs.values():
        if p > 1e-12:
            entropy -= p * math.log(p)
    return entropy


class OnlineLeveragingBaggingClassifier(OnlineUQModel):
    """True O(1) Leveraging Bagging ensemble of River Hoeffding Trees with per-tree ADWIN.

    Exposes:
      - Aggregated class probability distribution P(y | x_t)
      - Predictive Shannon Entropy H(P) (total uncertainty)
      - Mutual Information I(y; M | x_t) (epistemic disagreement across ensemble trees)
    """

    def __init__(
        self,
        n_models: int = 7,
        leveraging_lambda: float = 6.0,
        classes: tuple[int, ...] = (0, 1),
        adwin_delta: float = 0.002,
        seed: int = 42,
    ) -> None:
        self.n_models = max(2, n_models)
        self.leveraging_lambda = leveraging_lambda
        self.classes = classes
        self.adwin_delta = adwin_delta
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._n_updates = 0
        self.members = [self._build_tree(i) for i in range(self.n_models)]
        self.member_detectors = [drift.ADWIN(delta=adwin_delta) for _ in range(self.n_models)]

    def _build_tree(self, idx: int) -> tree.HoeffdingTreeClassifier:
        return tree.HoeffdingTreeClassifier(
            grace_period=40 + 5 * (idx % 4),
            delta=1e-5,
            leaf_prediction="nba",
        )

    def predict_with_uncertainty(self, x: dict[str, float | int | str]) -> dict[str, Any]:
        agg_probs: dict[int, float] = {c: 0.0 for c in self.classes}
        member_entropies: list[float] = []

        for member in self.members:
            raw = member.predict_proba_one(x) or {}
            # Normalize over known classes with uniform fallback during cold start
            total = sum(float(raw.get(c, 0.0)) for c in self.classes)
            if total <= 1e-12:
                dist = {c: 1.0 / len(self.classes) for c in self.classes}
            else:
                dist = {c: float(raw.get(c, 0.0)) / total for c in self.classes}
            for c in self.classes:
                agg_probs[c] += dist[c] / self.n_models
            member_entropies.append(_shannon_entropy(dist))

        total_entropy = _shannon_entropy(agg_probs)
        expected_member_entropy = float(np.mean(member_entropies))
        mutual_info = max(0.0, total_entropy - expected_member_entropy)
        y_hat = max(agg_probs.items(), key=lambda kv: kv[1])[0]

        return {
            "y_hat": int(y_hat),
            "proba": agg_probs,
            "predictive_entropy": float(total_entropy),
            "epistemic_uncertainty": float(mutual_info),
        }

    def learn_one(self, x: dict[str, float | int | str], y: float | int) -> None:
        y_int = int(y)
        weights = self._rng.poisson(self.leveraging_lambda, size=self.n_models)
        for idx, (member, detector, k) in enumerate(zip(self.members, self.member_detectors, weights)):
            # Track per-tree 0/1 error in ADWIN for Leveraging Bagging tree reset
            pred = member.predict_one(x)
            err = 0.0 if (pred is not None and int(pred) == y_int) else 1.0
            detector.update(err)
            if detector.drift_detected:
                self.members[idx] = self._build_tree(idx + self._n_updates + 1)
                self.member_detectors[idx] = drift.ADWIN(delta=self.adwin_delta)
                member = self.members[idx]

            # Cap inner loop to keep per-event latency strictly bounded
            steps = min(int(k), 12)
            for _ in range(steps):
                member.learn_one(x, y_int)
        self._n_updates += 1

    def reset_on_drift(self) -> None:
        """Reset half of the forest when global concept drift is detected."""
        n_reset = max(1, self.n_models // 2)
        for i in range(n_reset):
            idx = (self._n_updates + i) % self.n_models
            self.members[idx] = self._build_tree(idx + self._n_updates + 1)
            self.member_detectors[idx] = drift.ADWIN(delta=self.adwin_delta)
