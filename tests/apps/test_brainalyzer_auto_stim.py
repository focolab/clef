"""
Tests for timed full-field stimulation in brainalyzer_logic (logic_parameters.auto_stim)
and the mightex_polygon "full_field" action.

BrainalyzerLogic is driven frame by frame the way ClosedLoopEngine drives it
(process_sample, then check_logic), without starting the GUI worker.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apps.io.output_device.mightex_polygon_output import MightexPolygonOutput
from apps.logic.brainalyzer_logic import BrainalyzerLogic

NZ = 4  # z-planes per volume
LIGHT = "ldi-470"
OTHER = "ldi-640"
FRAME = {"camera": np.zeros((2, 2), dtype=np.uint16)}


def make_logic(auto_stim=None, output_devices=("polygon", LIGHT, OTHER), num_samples=None):
    config = {
        "num_z_planes": NZ,
        "default_light_source": LIGHT,
        "light_sources": [
            {"name": LIGHT, "intensity_type": "int", "intensity_min": 0, "intensity_max": 100},
            {"name": OTHER, "intensity_type": "int", "intensity_min": 0, "intensity_max": 100},
        ],
    }
    if auto_stim is not None:
        config["auto_stim"] = auto_stim
    return BrainalyzerLogic(
        "brainalyzer",
        config,
        output_devices={name: object() for name in output_devices},
        input_devices={"camera": object()},
        config_manager=session(num_samples) if num_samples is not None else None,
    )


def session(num_samples):
    """Stand-in ConfigManager with just a session config."""
    return SimpleNamespace(
        session_config=SimpleNamespace(session_parameters={"num_samples": num_samples})
    )


def auto(pulses, **defaults):
    return {"enabled": True, "intensity": 50, "duration_vols": 2, **defaults, "pulses": pulses}


def run(logic, n_frames, before_check=None):
    """Acquire n_frames; return {frames acquired: updates} for frames with updates."""
    out = {}
    for _ in range(n_frames):
        logic.process_sample(FRAME)
        if before_check:
            before_check(logic)
        upd = logic.check_logic()
        if upd:
            out[logic.sample_count] = upd
    return out


def light_changes(updates, light=LIGHT):
    """[(frame count, intensity)] for each update to one light source."""
    return [(f, u[light]["intensity"]) for f, u in updates.items() if light in u]


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------

def test_pulses_start_and_end_on_volume_boundaries():
    logic = make_logic(auto([{"start_vol": 3}, {"start_vol": 7, "duration_vols": 5}, {"start_vol": 20}]))
    updates = run(logic, 25 * NZ)

    # Light on before the first frame of start_vol, off before the first
    # frame of start_vol + duration_vols
    assert light_changes(updates) == [
        (3 * NZ, 50), (5 * NZ, 0),
        (7 * NZ, 50), (12 * NZ, 0),
        (20 * NZ, 50), (22 * NZ, 0),
    ]
    for f in (3 * NZ, 7 * NZ, 20 * NZ):
        assert updates[f]["polygon"] == {"action": "full_field"}

    logged = [(p["stim_on"], p["stim_off"]) for p in logic.stim_param_list]
    assert logged == [(3 * NZ, 5 * NZ), (7 * NZ, 12 * NZ), (20 * NZ, 22 * NZ)]
    events = [p["event"] for p in logic.stim_param_list]
    assert [e["event_type"] for e in events] == ["auto-full-field"] * 3
    assert [e["pulse_index"] for e in events] == [0, 1, 2]


def test_irregular_schedule_with_per_pulse_overrides():
    # e.g. a generated schedule: uneven gaps, an intensity ramp, a second light source
    pulses = [
        {"start_vol": 1, "intensity": 10},
        {"start_vol": 4, "intensity": 40, "duration_vols": 1},
        {"start_vol": 6, "light_source": OTHER, "intensity": 70},
        {"start_vol": 31, "intensity": 100},
    ]
    logic = make_logic(auto(pulses))
    updates = run(logic, 35 * NZ)
    assert light_changes(updates) == [
        (1 * NZ, 10), (3 * NZ, 0),
        (4 * NZ, 40), (5 * NZ, 0),
        (31 * NZ, 100), (33 * NZ, 0),
    ]
    assert light_changes(updates, OTHER) == [(6 * NZ, 70), (8 * NZ, 0)]
    md = logic.get_metadata()
    assert [p["intensity"] for p in md["auto_stim"]["pulses"]] == [10, 40, 70, 100]


def test_pulses_after_the_session_ends_are_never_started():
    logic = make_logic(auto([{"start_vol": 2}, {"start_vol": 50}]))
    run(logic, 10 * NZ)
    assert len(logic.stim_param_list) == 1


def test_disabled_or_absent_does_nothing():
    for cfg in (None, {**auto([{"start_vol": 2}]), "enabled": False}):
        logic = make_logic(cfg)
        assert run(logic, 10 * NZ) == {}
        assert logic.stim_param_list == []


def test_light_source_defaults_to_default_light_source():
    logic = make_logic(auto([{"start_vol": 2}]))
    assert logic.auto_stim["pulses"][0]["light_source"] == LIGHT


# ---------------------------------------------------------------------------
# Session length (session num_samples)
# ---------------------------------------------------------------------------

def test_warns_about_pulses_the_session_end_skips_or_cuts_short(caplog):
    # 10-volume session: pulse 1 is on through volume 11, pulse 2 starts after the end
    pulses = [{"start_vol": 3}, {"start_vol": 7, "duration_vols": 5}, {"start_vol": 13}]
    with caplog.at_level("WARNING"):
        logic = make_logic(auto(pulses), num_samples=10 * NZ)
    assert "pulses [2] start at or after volume 10" in caplog.text
    assert "pulses [1] are still on when the session ends after volume 9" in caplog.text

    updates = run(logic, 10 * NZ)
    assert light_changes(updates) == [(3 * NZ, 50), (5 * NZ, 0), (7 * NZ, 50)]


def test_pulse_due_as_the_session_ends_is_not_started():
    # The engine runs the logic once more after the last frame; no volume follows
    logic = make_logic(auto([{"start_vol": 10}]), num_samples=10 * NZ)
    assert run(logic, 10 * NZ) == {}
    assert logic.stim_param_list == []


@pytest.mark.parametrize("num_samples", [10 * NZ, -1])  # ends with the session; open-ended
def test_no_warning_when_every_pulse_fits(caplog, num_samples):
    with caplog.at_level("WARNING"):
        logic = make_logic(auto([{"start_vol": 8}]), num_samples=num_samples)
    assert "auto_stim pulses" not in caplog.text
    assert light_changes(run(logic, 10 * NZ)) == [(8 * NZ, 50), (10 * NZ, 0)]


# ---------------------------------------------------------------------------
# Manual GUI stimulation is disabled while auto_stim is enabled
# ---------------------------------------------------------------------------

def gui_event_at(frame):
    """before_check hook: a GUI full-field click arrives after this frame count."""
    def inject(logic):
        if logic.sample_count == frame:
            logic.current_event = {
                "event_type": "full-field-button",
                "stim_intensity": 20,
                "light_source": LIGHT,
                "stim_duration_vols": 3,
            }
    return inject


@pytest.mark.parametrize("frame", [2 * NZ + 1, 4 * NZ + 2])  # between pulses, during a pulse
def test_gui_event_is_ignored_while_auto_stim_is_enabled(frame):
    # The worker disables its buttons, so this is only a guard
    logic = make_logic(auto([{"start_vol": 3}, {"start_vol": 8}]))
    updates = run(logic, 12 * NZ, before_check=gui_event_at(frame))
    assert light_changes(updates) == [(3 * NZ, 50), (5 * NZ, 0), (8 * NZ, 50), (10 * NZ, 0)]
    assert [p["event"]["event_type"] for p in logic.stim_param_list] == ["auto-full-field"] * 2
    assert logic.current_event is None


def test_gui_events_still_work_without_auto_stim():
    logic = make_logic(None)
    updates = run(logic, 8 * NZ, before_check=gui_event_at(2 * NZ + 1))
    assert light_changes(updates) == [(2 * NZ + 1, 20), (6 * NZ, 0)]


@pytest.mark.parametrize("cfg, expected", [(None, False), (auto([{"start_vol": 3}]), True)])
def test_worker_is_told_whether_auto_stim_is_enabled(monkeypatch, cfg, expected):
    # Stand-in module, as the real worker needs pyqtgraph (not a test dependency)
    import sys
    from types import ModuleType

    started = {}

    class FakeWorker:
        def __init__(self, conn, vis_args):
            started["vis_args"] = vis_args

        def start(self):
            pass

    fake_module = ModuleType("apps.logic.brainalyzer_worker")
    fake_module.BrainalyzerWorker = FakeWorker
    monkeypatch.setitem(sys.modules, "apps.logic.brainalyzer_worker", fake_module)
    logic = make_logic(cfg)
    # Normally resolved from the camera in initialize_model
    logic.xsize = logic.ysize = 2
    logic.camera_roi = (0, 0, 2, 2)
    logic.shm_names = []
    logic.image_count_shm_name = None
    logic._start_worker()
    assert started["vis_args"]["auto_stim_enabled"] is expected


# ---------------------------------------------------------------------------
# Missing output devices (e.g. recording playback)
# ---------------------------------------------------------------------------

def test_without_output_devices_pulses_are_logged_but_not_sent():
    logic = make_logic(auto([{"start_vol": 3}, {"start_vol": 8}]), output_devices=())
    assert run(logic, 10 * NZ) == {}
    assert [p["stim_on"] for p in logic.stim_param_list] == [3 * NZ, 8 * NZ]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "cfg, msg",
    [
        (auto([]), "non-empty list"),
        ({"enabled": True, "intensity": 50, "duration_vols": 2}, "non-empty list"),
        (auto([30]), "mapping"),
        (auto([{"start_vol": 0}]), "start_vol must be >= 1"),
        (auto([{"start_vol": 3, "duration_vols": 0}]), "duration_vols must be >= 1"),
        (auto([{"start_vol": 3}], intensity=150), "outside"),
        (auto([{"start_vol": 3, "intensity": -1}]), "outside"),
        (auto([{"start_vol": 3, "frame": 12}]), "unknown keys"),
        ({**auto([{"start_vol": 3}]), "interval_vols": 47}, "unknown auto_stim keys"),
        ({"enabled": True, "duration_vols": 2, "pulses": [{"start_vol": 3}]}, "intensity"),
        ({"enabled": True, "intensity": 5, "pulses": [{"start_vol": 3}]}, "duration_vols"),
        # pulses[0] is on through volume 4: volume 5 must stay dark
        (auto([{"start_vol": 3}, {"start_vol": 5}]), r"pulses\[1\].*after volume 5"),
        (auto([{"start_vol": 10}, {"start_vol": 3}]), r"pulses\[1\]"),
    ],
)
def test_bad_config_is_rejected(cfg, msg):
    with pytest.raises(ValueError, match=msg):
        make_logic(cfg)


def test_one_dark_volume_between_pulses_is_enough():
    logic = make_logic(auto([{"start_vol": 3}, {"start_vol": 6}]))
    assert light_changes(run(logic, 9 * NZ)) == [(3 * NZ, 50), (5 * NZ, 0), (6 * NZ, 50), (8 * NZ, 0)]


# ---------------------------------------------------------------------------
# Loading from logic_config.yaml
# ---------------------------------------------------------------------------

def test_auto_stim_loads_from_a_logic_config_yaml(tmp_path):
    from core.config.config_manager import ConfigManager
    from core.io.io_manager import IOManager
    from core.logic.logic_manager import LogicManager

    (tmp_path / "logic_config.yaml").write_text(
        """
logic_algorithms:
  - logic_algorithm_name: "brainalyzer"
    logic_class: "brainalyzer_logic"
    logic_parameters:
      default_light_source: "ldi-470"
      light_sources:
        - {name: "ldi-470", intensity_type: "int", intensity_min: 0, intensity_max: 100}
      auto_stim:
        enabled: true
        intensity: 50
        duration_vols: 4
        pulses:
          - {start_vol: 30}
          - {start_vol: 77, duration_vols: 8, intensity: 80}
    io_parameters:
      output_device_names: []
      input_device_names: []
"""
    )
    cm = ConfigManager()
    cm.load_io_config()
    cm.load_logic_config(tmp_path / "logic_config.yaml")
    io = IOManager(config_manager=cm, apps_io_dir=Path("__nonexistent__"))
    lm = LogicManager(config_manager=cm, io_manager=io)

    logic = lm.get_logic("brainalyzer")
    assert logic.logic_class == "brainalyzer_logic"
    assert logic.auto_stim == {
        "pulses": [
            {"start_vol": 30, "duration_vols": 4, "intensity": 50, "light_source": "ldi-470"},
            {"start_vol": 77, "duration_vols": 8, "intensity": 80, "light_source": "ldi-470"},
        ]
    }


# ---------------------------------------------------------------------------
# mightex_polygon full_field action
# ---------------------------------------------------------------------------

class FakeSLMCore:
    def __init__(self):
        self.uploaded = None

    def setSLMImage(self, dev, pixels):
        self.uploaded = np.array(pixels)


def test_polygon_full_field_fills_and_uploads_the_mask():
    dev = MightexPolygonOutput("polygon", {})
    dev.mmc = FakeSLMCore()
    dev.slm_device = "Mightex"
    dev._mask_array = np.zeros((3, 5), dtype=np.uint8)

    dev._update_output(action="full_field")

    assert (dev._mask_array == 255).all()
    assert dev.mmc.uploaded.shape == (15,) and (dev.mmc.uploaded == 255).all()
