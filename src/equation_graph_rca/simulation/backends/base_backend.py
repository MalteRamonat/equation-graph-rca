"""Abstract SimulationBackend interface.

Swap concrete backends without changing pipeline code.
Only the OMC backend is viable for fluid models (FMUs fail on IF97 init).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from equation_graph_rca.config.settings import ModelConfig


class SimulationBackend(ABC):
    """Run one simulation and return a time-indexed DataFrame."""

    @abstractmethod
    def run(
        self,
        model_cfg: ModelConfig,
        start_values: dict[str, float] | None = None,
        output_dir_override: "str | None" = None,
    ) -> pd.DataFrame:
        """Run a single simulation.

        Args:
            model_cfg: Model settings (paths, stop_time, step_size, …).
            start_values: Optional parameter overrides, e.g. {"pipe1.diameter": 0.05}.
            output_dir_override: If given, use this directory instead of model_cfg.output_dir.

        Returns:
            Time-indexed DataFrame; columns are variable names.

        Raises:
            RuntimeError: if the simulation fails.
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the backend is properly configured."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier, e.g. 'omc'."""
        ...
