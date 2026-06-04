"""OMPython-based simulation backend.

Reused from Sim2DBN/src/backends/ompython_backend.py with updated import paths.
This is the only viable backend for fluid models — FMUs fail on IF97 init.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from equation_graph_rca.simulation.backends.base_backend import SimulationBackend
from equation_graph_rca.config.settings import ModelConfig
from equation_graph_rca.structure.omc_interface import (
    create_omc_session,
    load_model,
    simulate_model,
)

logger = logging.getLogger(__name__)


class OMCBackend(SimulationBackend):
    """Simulate a Modelica model via OpenModelica's OMPython ZMQ interface."""

    @property
    def name(self) -> str:
        return "omc"

    def is_available(self) -> bool:
        session = create_omc_session()
        if session is None:
            return False
        try:
            session.sendExpression("quit()")
        except Exception:
            pass
        return True

    def run(
        self,
        model_cfg: ModelConfig,
        start_values: dict[str, float] | None = None,
        output_dir_override: "str | None" = None,
    ) -> pd.DataFrame:
        """Run a simulation and return a time-indexed DataFrame.

        Args:
            model_cfg: Model configuration.
            start_values: Optional parameter overrides.
            output_dir_override: Use this directory for OMC output instead of default.

        Returns:
            Time-indexed DataFrame.

        Raises:
            RuntimeError: on simulation failure.
        """
        session = create_omc_session()
        if session is None:
            raise RuntimeError("Could not start OMC session — is OpenModelica installed?")

        output_dir = Path(output_dir_override) if output_dir_override else model_cfg.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            if not load_model(session, model_cfg.mo_file):
                raise RuntimeError(
                    f"OMC failed to load {model_cfg.mo_file.name} "
                    f"(model class: {model_cfg.model_name})"
                )

            sim_result = simulate_model(
                session,
                model_cfg.model_name,
                output_dir,
                start_time=model_cfg.sim_start_time,
                stop_time=model_cfg.sim_stop_time,
                number_of_intervals=model_cfg.n_intervals,
                tolerance=model_cfg.sim_tolerance,
                start_values=start_values,
            )
        finally:
            try:
                session.sendExpression("quit()")
            except Exception:
                pass

        if sim_result is None or not sim_result.success:
            msg = sim_result.messages if sim_result else "simulate_model returned None"
            raise RuntimeError(f"OMC simulation failed: {msg}")

        if sim_result.data is None:
            raise RuntimeError("OMC simulation succeeded but produced no data")

        logger.info("Simulation complete: %d rows × %d cols", *sim_result.data.shape)
        return sim_result.data
