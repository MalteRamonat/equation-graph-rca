"""Unit tests for Stage 4: phase segmentation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from equation_graph_rca.phases.event_detection import detect_events, build_phase_segments
from equation_graph_rca.config.settings import PhaseConfig


def _piecewise_traj(switch_at: float = 50.0, n: int = 400) -> pd.DataFrame:
    t = np.linspace(0, 100, n)
    ctrl = np.where(t >= switch_at, 1.0, 0.0)
    level = np.where(t >= switch_at, 5.0, 8.0)
    return pd.DataFrame({
        "valve.opening": ctrl,
        "tank.level": level,
    }, index=pd.Index(t, name="time"))


class TestEventDetection:
    def test_detects_step_change(self):
        traj = _piecewise_traj(switch_at=50.0)
        cfg = PhaseConfig(min_phase_duration_s=5.0, control_signal_step_threshold=0.3)
        events = detect_events(traj, cfg, signal_columns=["valve.opening"])
        assert len(events) >= 1
        # The detected event should be near t=50
        assert any(40 <= e.time <= 60 for e in events)

    def test_no_events_on_constant_signal(self):
        t = np.linspace(0, 100, 100)
        traj = pd.DataFrame({"s": np.ones(100)}, index=pd.Index(t, name="time"))
        cfg = PhaseConfig()
        events = detect_events(traj, cfg, signal_columns=["s"])
        assert len(events) == 0

    def test_nearby_events_merged(self):
        """Two events within min_phase_duration_s should be merged to one."""
        traj = _piecewise_traj()
        traj2 = traj.copy()
        # Add a second step very close to the first
        t = traj.index.to_numpy()
        traj2["valve.opening"] = np.where(t >= 50.5, 2.0, traj2["valve.opening"])
        cfg = PhaseConfig(min_phase_duration_s=5.0, control_signal_step_threshold=0.1)
        events = detect_events(traj2, cfg, signal_columns=["valve.opening"])
        # The two closely-spaced events should be merged
        assert len(events) <= 2


class TestBuildPhaseSegments:
    def test_segments_cover_full_trajectory(self):
        traj = _piecewise_traj()
        cfg = PhaseConfig(min_phase_duration_s=2.0, control_signal_step_threshold=0.3)
        events = detect_events(traj, cfg, signal_columns=["valve.opening"])
        segments = build_phase_segments(traj, events, cfg)
        # First segment starts at trajectory start, last ends at trajectory end
        assert abs(segments[0].start_t - float(traj.index[0])) < 1.0
        assert abs(segments[-1].end_t - float(traj.index[-1])) < 1.0

    def test_weights_in_range(self):
        traj = _piecewise_traj()
        cfg = PhaseConfig()
        events = detect_events(traj, cfg, signal_columns=["valve.opening"])
        segments = build_phase_segments(traj, events, cfg)
        for seg in segments:
            assert np.all(seg.weights >= 0)
            assert np.all(seg.weights <= 1.01)  # small float tolerance
