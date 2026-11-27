"""Abstract base interface for O(1) incremental uncertainty-aware models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class OnlineUQModel(ABC):
    """Base contract for online learners that expose point predictions and epistemic uncertainty."""

    @abstractmethod
    def predict_with_uncertainty(self, x: dict[str, float | int | str]) -> dict[str, Any]:
        """Return point prediction and epistemic uncertainty without updating model state."""

    @abstractmethod
    def learn_one(self, x: dict[str, float | int | str], y: float | int) -> None:
        """Perform a single O(1) incremental update on one (x_t, y_t) observation."""

    @abstractmethod
    def reset_on_drift(self) -> None:
        """Optionally adapt or partially reset ensemble members after severe concept drift."""
