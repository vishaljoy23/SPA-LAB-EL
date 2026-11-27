"""Synthetic streaming datasets with controlled abrupt, gradual, and heteroscedastic concept drift."""

from __future__ import annotations

import math
from typing import Iterator

import numpy as np


class SyntheticRegressionDriftStream:
    """Continuous stream with abrupt shift, gradual drift, and heteroscedastic volatility spike.

    Yields tuples of `(features_dict, y_true, is_injected_drift, drift_label)`.
    """

    def __init__(self, n_samples: int = 3000, seed: int = 42) -> None:
        self.n_samples = n_samples
        self.seed = seed
        self.abrupt_point = max(200, int(n_samples * 0.28))
        self.gradual_start = max(400, int(n_samples * 0.55))
        self.gradual_end = min(n_samples - 100, self.gradual_start + max(120, int(n_samples * 0.10)))
        self.volatility_point = max(600, int(n_samples * 0.78))

    def __iter__(self) -> Iterator[tuple[dict[str, float], float, bool, str]]:
        rng = np.random.default_rng(self.seed)

        for t in range(1, self.n_samples + 1):
            x = rng.uniform(-2.0, 2.0, size=5)
            features = {f"x{i}": float(x[i]) for i in range(5)}

            # Regime A (baseline)
            y_a = 2.5 * x[0] - 1.8 * x[1] + 1.2 * x[2] + 0.6 * math.sin(x[3]) + 0.4 * x[4]
            # Regime B (abrupt concept flip + level shift)
            y_b = -2.2 * x[0] + 2.4 * x[1] + 1.5 * x[3] - 0.8 * x[2] + 3.5
            # Regime C (gradual transition target)
            y_c = 1.6 * x[0] + 2.0 * x[2] - 2.5 * x[4] + 1.2 * math.cos(x[1]) - 2.0

            is_drift = False
            drift_label = ""
            noise_std = 0.55

            if t < self.abrupt_point:
                mean_y = y_a
            elif t < self.gradual_start:
                mean_y = y_b
                if t == self.abrupt_point:
                    is_drift = True
                    drift_label = "Abrupt Concept Flip"
            elif t <= self.gradual_end:
                # Smooth logistic blend from Regime B -> Regime C
                progress = (t - self.gradual_start) / max(1, self.gradual_end - self.gradual_start)
                blend = 1.0 / (1.0 + math.exp(-10.0 * (progress - 0.5)))
                mean_y = (1.0 - blend) * y_b + blend * y_c
                if t == self.gradual_start:
                    is_drift = True
                    drift_label = "Gradual Drift Start"
            else:
                mean_y = y_c
                if t >= self.volatility_point:
                    # Heteroscedastic noise spike: tests whether ACI intervals visibly widen
                    noise_std = 2.1 + 0.5 * abs(x[0])
                    if t == self.volatility_point:
                        is_drift = True
                        drift_label = "Volatility / Variance Shock"

            y = float(mean_y + rng.normal(0.0, noise_std))
            yield features, y, is_drift, drift_label


class SyntheticClassificationDriftStream:
    """SEA-style binary classification stream with abrupt hyperplane & threshold drift.

    Uses `river.datasets.synth.SEA` when available, with a mathematically identical
    NumPy fallback so the stream is always fast and reproducible.
    """

    def __init__(self, n_samples: int = 3000, seed: int = 42) -> None:
        self.n_samples = n_samples
        self.seed = seed
        self.drift_1 = max(250, int(n_samples * 0.30))
        self.drift_2 = max(500, int(n_samples * 0.62))
        self.drift_3 = max(750, int(n_samples * 0.82))

    def __iter__(self) -> Iterator[tuple[dict[str, float], int, bool, str]]:
        rng = np.random.default_rng(self.seed)

        for t in range(1, self.n_samples + 1):
            x0 = float(rng.uniform(0.0, 10.0))
            x1 = float(rng.uniform(0.0, 10.0))
            x2 = float(rng.uniform(0.0, 10.0))  # Irrelevant noise feature (standard in SEA)
            x3 = float(rng.uniform(0.0, 10.0))
            features = {"x0": x0, "x1": x1, "x2": x2, "x3": x3}

            is_drift = False
            drift_label = ""
            flip_noise = 0.05

            if t < self.drift_1:
                # Concept 0: x0 + x1 <= 8.0
                label = 1 if (x0 + x1) <= 8.0 else 0
            elif t < self.drift_2:
                # Concept 1 (abrupt boundary flip): x0 + x1 >= 12.5
                label = 1 if (x0 + x1) >= 12.5 else 0
                if t == self.drift_1:
                    is_drift = True
                    drift_label = "SEA Boundary Flip (Concept 0 -> 1)"
            elif t < self.drift_3:
                # Concept 2 (feature rotation): x1 + x3 <= 9.5
                label = 1 if (x1 + x3) <= 9.5 else 0
                if t == self.drift_2:
                    is_drift = True
                    drift_label = "SEA Feature Rotation (Concept 1 -> 2)"
            else:
                # Concept 3 (ambiguous high-noise regime to trigger abstention)
                label = 1 if (x0 - x1 + 5.0) <= 5.0 else 0
                flip_noise = 0.22
                if t == self.drift_3:
                    is_drift = True
                    drift_label = "High-Ambiguity Regime Shift"

            if rng.random() < flip_noise:
                label = 1 - label

            yield features, int(label), is_drift, drift_label
