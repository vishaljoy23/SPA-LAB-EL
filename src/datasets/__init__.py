"""Synthetic and real-world concept drift stream generators."""

from src.datasets.real_world import BikeSharingDriftStream, Elec2Stream
from src.datasets.synthetic import (
    SyntheticClassificationDriftStream,
    SyntheticRegressionDriftStream,
)

DATASET_REGISTRY = {
    "synthetic_regression_drift": ("regression", SyntheticRegressionDriftStream),
    "bike_sharing_demand": ("regression", BikeSharingDriftStream),
    "synthetic_classification_sea": ("classification", SyntheticClassificationDriftStream),
    "elec2_price_shift": ("classification", Elec2Stream),
}


def load_stream(name: str, n_samples: int = 3000, seed: int = 42):
    """Instantiate a named stream generator and return (task_type, iterator)."""
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset {name!r}. Available: {sorted(DATASET_REGISTRY)}")
    task_type, cls = DATASET_REGISTRY[name]
    return task_type, cls(n_samples=n_samples, seed=seed)


__all__ = [
    "DATASET_REGISTRY",
    "load_stream",
    "SyntheticRegressionDriftStream",
    "SyntheticClassificationDriftStream",
    "Elec2Stream",
    "BikeSharingDriftStream",
]
