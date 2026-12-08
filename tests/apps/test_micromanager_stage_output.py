"""Tests for MicroManagerStageOutput saving and restoring its pre-session state."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[2].parent))

# Mock pycromanager before importing the module
sys.modules["pycromanager"] = MagicMock()

from apps.io.output_device.micromanager_stage_output import MicroManagerStageOutput


def _make_stage(num_z_planes=40, ttl_device="TTL1-8"):
    stage = MicroManagerStageOutput(
        name="z_stage",
        config={"num_z_planes": num_z_planes, "z_step_size_um": 1.0, "ttl_device": ttl_device},
    )
    stage.mmc = MagicMock()
    stage.mmc.getFocusDevice.return_value = "ZStage"
    stage.mmc.getProperty.return_value = "17"
    return stage


def test_saves_ttl_state():
    stage = _make_stage()

    state = stage._save_state()

    assert state == {
        "stage_device": "ZStage",
        "ttl_device": "TTL1-8",
        "ttl_state": "17",
    }
    stage.mmc.getProperty.assert_called_once_with("TTL1-8", "State")


def test_single_plane_saves_nothing():
    stage = _make_stage(num_z_planes=1)
    assert stage._save_state() is None


def test_no_ttl_device_saves_no_ttl_state():
    stage = _make_stage(ttl_device=None)
    state = stage._save_state()
    assert state["ttl_state"] is None
    stage.mmc.getProperty.assert_not_called()


def test_restore_stops_sequences_returns_to_zero_and_puts_back_ttl_state():
    stage = _make_stage()
    stage.save_state()

    stage.restore_state()

    stage.mmc.stopStageSequence.assert_called_once_with("ZStage")
    stage.mmc.setPosition.assert_called_once_with("ZStage", 0)
    stage.mmc.stopPropertySequence.assert_called_once_with("TTL1-8", "State")
    stage.mmc.setProperty.assert_called_once_with("TTL1-8", "State", "17")


def test_restore_without_ttl_device_only_moves_stage():
    stage = _make_stage(ttl_device=None)
    stage.save_state()

    stage.restore_state()

    stage.mmc.setPosition.assert_called_once_with("ZStage", 0)
    stage.mmc.stopPropertySequence.assert_not_called()
    stage.mmc.setProperty.assert_not_called()


def test_close_does_not_move_stage():
    stage = _make_stage()
    stage.close()
    stage.mmc.setPosition.assert_not_called()


@pytest.mark.parametrize("z", [0.0, 0.05, -0.05])
def test_connect_accepts_z_at_zero(z):
    stage = _make_stage()
    stage.mmc.getPosition.return_value = z
    stage._check_at_zero()


@pytest.mark.parametrize("z", [2.5, -19.5])
def test_connect_refuses_z_away_from_zero(z):
    stage = _make_stage()
    stage.mmc.getPosition.return_value = z
    with pytest.raises(RuntimeError, match="Set it to 0"):
        stage._check_at_zero()


def test_connect_checks_z():
    stage = MicroManagerStageOutput(name="z_stage", config={})
    core = sys.modules["pycromanager"].Core.return_value
    core.getFocusDevice.return_value = "ZStage"
    core.getPosition.return_value = 3.0
    with pytest.raises(RuntimeError, match="z=3.0"):
        stage.connect()
    # Refused before save_state(), so close() won't restore (move) anything
    assert stage._saved_state is None


def _configure(ttl_state):
    stage = MicroManagerStageOutput(
        name="z_stage",
        config={"num_z_planes": 3, "z_step_size_um": 1.0, "ttl_device": "TTL1-8", "ttl_state": ttl_state},
    )
    stage.mmc = MagicMock()
    stage.mmc.getFocusDevice.return_value = "ZStage"
    stage.configure()
    return stage.mmc


def test_configure_with_ttl_state_runs_the_ttl_sequence():
    mmc = _configure("18")
    mmc.startStageSequence.assert_called_once_with("ZStage")
    mmc.loadPropertySequence.assert_called_once()
    mmc.startPropertySequence.assert_called_once_with("TTL1-8", "State")


def test_configure_without_ttl_state_leaves_the_ttl_sequence_stopped():
    # Structural scans: TTL1-8 State is left to whatever a config preset sets
    mmc = _configure(None)
    mmc.startStageSequence.assert_called_once_with("ZStage")
    mmc.stopPropertySequence.assert_called_once_with("TTL1-8", "State")
    mmc.loadPropertySequence.assert_not_called()
    mmc.startPropertySequence.assert_not_called()
