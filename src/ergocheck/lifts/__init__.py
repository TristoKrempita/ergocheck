"""Lift plugins -- each lift implements the LiftPlugin protocol."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ergocheck.segment import Rep


class LiftPlugin(Protocol):
    """Interface that every lift plugin must implement."""

    name: str
    required_view: str  # e.g. "side"

    def driver_signal(
        self, landmarks_df: pd.DataFrame, timestamps: np.ndarray
    ) -> np.ndarray:
        """Extract the 1D driver signal used for rep detection.

        Returns one value per unique frame in landmarks_df.
        """
        ...

    @property
    def signal_direction(self) -> str:
        """'down' if driver dips each rep (squat), 'up' if it rises (pull-up)."""
        ...

    def rep_features(
        self,
        rep: Rep,
        landmarks_df: pd.DataFrame,
        timestamps: np.ndarray,
        side: str,
    ) -> dict:
        """Compute per-rep metrics specific to this lift."""
        ...

    def flags(self, rep_features: dict, rep_number: int, set_features: dict) -> list[str]:
        """Generate form flags for a single rep given its features and set-level context."""
        ...


def get_plugin(lift_name: str) -> LiftPlugin:
    """Look up a lift plugin by name."""
    from ergocheck.lifts.squat import SquatPlugin

    plugins: dict[str, type] = {
        "squat": SquatPlugin,
    }
    if lift_name not in plugins:
        available = ", ".join(sorted(plugins.keys()))
        raise ValueError(f"Unknown lift '{lift_name}'. Available: {available}")
    return plugins[lift_name]()
