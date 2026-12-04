"""
Tests for the NeuroPAL structural scan app:
  - channel_sequence_logic (sequencing + validation)
  - multichannel_zstack_data_interface (hyperstack saving)
  - mm_config_group / mm_camera_exposure save_state/restore_state, mm_dac_lightsource zeroing
  - micromanager_stage TTL handling
  - end-to-end run of apps/config/neuropal_structural through the real CLEF
    managers/engine against a simulated Micro-Manager core
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tifffile")

from core.config.config_manager import ConfigManager
from core.utils import clef_cli

REPO = Path(__file__).resolve().parents[2]
APP_DIR = REPO / "apps" / "config" / "neuropal_structural"

CHANNELS = ["405", "561-700-75m", "488-700-75m", "561"]
EXPOSURES = {"405": 150.0, "561-700-75m": 150.0, "488-700-75m": 150.0, "561": 100.0}
LASER_VOLTS = {"405": ("DAC405", 3.5), "561-700-75m": ("DAC561", 1.5),
               "488-700-75m": ("DAC488", 1.5), "561": ("DAC561", 1.5)}


# ---------------------------------------------------------------------------
# Simulated Micro-Manager core
# ---------------------------------------------------------------------------

class _ROI:
    def __init__(self, w, h):
        self.w, self.h = w, h

    def getX(self):
        return 0

    def getY(self):
        return 0

    def getWidth(self):
        return self.w

    def getHeight(self):
        return self.h


class FakeCore:
    """Minimal stateful stand-in for pycromanager.Core.

    Each snapped frame is filled with ``1000 * (channel index + 1) + z index``
    so the saved stack can be checked plane by plane.
    """

    W, H = 6, 4

    def __init__(self):
        self.props = {
            ("DAC405", "Volts"): 2.0,
            ("DAC488", "Volts"): 0.5,
            ("DAC561", "Volts"): 0.4,
            ("TTL1-8", "State"): 18.0,
        }
        self.configs = {"Channel": "488", "Mightex-Setup": "640-SP"}
        self.exposure = 20.0
        self.position = 0.0
        self.stage_seq = None
        self.stage_running = False
        self.stage_idx = 0
        self.prop_seq_running = {"TTL1-8": True}  # left on by a live session
        self.snaps = []  # (channel preset, exposure, z, mightex preset, {dac: volts})
        self._last = None

    # properties / configs / exposure
    def getProperty(self, dev, prop):
        return str(self.props[(dev, prop)])

    def setProperty(self, dev, prop, val):
        self.props[(dev, prop)] = float(val)

    def getCurrentConfig(self, group):
        return self.configs.get(group, "")

    def setConfig(self, group, preset):
        self.configs[group] = preset

    def waitForConfig(self, group, preset):
        pass

    def getExposure(self):
        return self.exposure

    def setExposure(self, ms):
        self.exposure = float(ms)

    # camera
    def getCameraDevice(self):
        return "PrimeBSI"

    def getROI(self):
        return _ROI(self.W, self.H)

    def setROI(self, *a):
        pass

    def snapImage(self):
        z = self.stage_seq[self.stage_idx] if self.stage_running else self.position
        ch = self.configs["Channel"]
        dacs = {dev: v for (dev, prop), v in self.props.items() if prop == "Volts"}
        self.snaps.append((ch, self.exposure, z, self.configs["Mightex-Setup"], dacs))
        ch_val = CHANNELS.index(ch) + 1 if ch in CHANNELS else 9
        z_idx = self.stage_idx if self.stage_running else 0
        self._last = np.full(self.W * self.H, 1000 * ch_val + z_idx, dtype=np.uint16)
        if self.stage_running:  # camera trigger advances the ASI ring buffer
            self.stage_idx = (self.stage_idx + 1) % len(self.stage_seq)

    def getImage(self):
        return self._last

    # stage / sequences
    def getFocusDevice(self):
        return "ZStage"

    def getPosition(self, dev):
        return self.position

    def setPosition(self, *args):
        self.position = float(args[-1])

    def waitForDevice(self, dev):
        pass

    def stopStageSequence(self, dev):
        self.stage_running = False

    def loadStageSequence(self, dev, seq):
        self.stage_seq = list(seq)

    def startStageSequence(self, dev):
        self.stage_running = True
        self.stage_idx = 0

    def stopPropertySequence(self, dev, prop):
        self.prop_seq_running[dev] = False

    def loadPropertySequence(self, dev, prop, seq):
        pass

    def startPropertySequence(self, dev, prop):
        self.prop_seq_running[dev] = True

    def stopSequenceAcquisition(self):
        pass


@pytest.fixture
def fake_core(monkeypatch):
    core = FakeCore()
    mod = types.ModuleType("pycromanager")

    class _Vec(list):  # mmcorej.DoubleVector / StrVector use .add()
        add = list.append

    mod.Core = lambda **kw: core
    mod.JavaObject = lambda name: _Vec()
    monkeypatch.setitem(sys.modules, "pycromanager", mod)
    return core


def _load_app_configs(tmp_path, **session_overrides):
    cm = ConfigManager()
    cm.load_all_configs(
        session_path=APP_DIR / "session_config.yaml",
        io_path=APP_DIR / "io_config.yaml",
        logic_path=APP_DIR / "logic_config.yaml",
    )
    cm.session_config.session_id = "test"
    # Don't pace the simulated camera at the real 200 ms/frame
    cm.io_config.input_devices[0].input_device_parameters["strobe_inter_frame_interval_ms"] = 1
    cm.session_config.sample_data_dir = str(tmp_path)
    for k, v in session_overrides.items():
        cm.session_config.session_parameters[k] = v
    return cm


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

class TestNeuropalStructuralEndToEnd:

    def test_full_run_produces_aligned_hyperstack_and_restores_hardware(self, fake_core, tmp_path):
        cm = _load_app_configs(tmp_path)
        assert clef_cli.run(cm) is True

        n_z = 40
        snaps = fake_core.snaps
        assert len(snaps) == len(CHANNELS) * n_z

        # Each block of 40 snaps uses one channel preset + its exposure, with the
        # condenser-safe Mightex preset, and walks the same z positions.
        expected_z = [-19.5 + i for i in range(n_z)]
        for c, ch in enumerate(CHANNELS):
            block = snaps[c * n_z:(c + 1) * n_z]
            assert {s[0] for s in block} == {ch}
            assert {s[1] for s in block} == {EXPOSURES[ch]}
            assert {s[3] for s in block} == {"640-Mirror"}
            assert [s[2] for s in block] == expected_z
            dac, volts = LASER_VOLTS[ch]
            assert {s[4][dac] for s in block} == {volts}

        # Live-imaging TTL property sequence was stopped and not restarted
        assert fake_core.prop_seq_running["TTL1-8"] is False

        # Presets, exposure and TTL State restored; lasers zeroed; stage stopped at z=0
        assert fake_core.configs == {"Channel": "488", "Mightex-Setup": "640-SP"}
        assert fake_core.props[("TTL1-8", "State")] == 18.0
        assert fake_core.exposure == 20.0
        for dac in ("DAC405", "DAC488", "DAC561"):
            assert fake_core.props[(dac, "Volts")] == 0.0
        assert fake_core.stage_running is False and fake_core.position == 0.0

        # One hyperstack, ZCYX, every plane holds the right (channel, z)
        out = tmp_path / "test_camera.tiff"
        assert out.exists()
        with tf.TiffFile(out) as t:
            assert t.series[0].axes == "ZCYX"
            data = t.asarray()
            ij = t.imagej_metadata
        assert data.shape == (n_z, len(CHANNELS), FakeCore.H, FakeCore.W)
        for z in range(n_z):
            for c in range(len(CHANNELS)):
                assert np.all(data[z, c] == 1000 * (c + 1) + z)

        assert ij["mode"] == "composite"
        assert ij["spacing"] == 1.0
        assert ij["Labels"][:4] == CHANNELS
        luts = ij["LUTs"]
        # 405 blue, 561-700-75m red, 488-700-75m green, 561 white
        assert [tuple(l[:, 255]) for l in luts] == [(0, 0, 255), (255, 0, 0), (0, 255, 0), (255, 255, 255)]

        # Single metadata file with the channel schedule
        md = (tmp_path / "test_metadata.json").read_text()
        assert '"channel_schedule"' in md
        assert len(list(tmp_path.glob("*metadata.json"))) == 1

    def test_num_samples_mismatch_fails_before_touching_hardware(self, fake_core, tmp_path):
        cm = _load_app_configs(tmp_path, num_samples=100)
        assert clef_cli.run(cm) is False
        assert fake_core.snaps == []
        assert fake_core.configs == {"Channel": "488", "Mightex-Setup": "640-SP"}
        assert fake_core.props[("DAC405", "Volts")] == 2.0


# ---------------------------------------------------------------------------
# channel_sequence_logic
# ---------------------------------------------------------------------------

class _Out:
    def __init__(self, config=None):
        self.config = config or {}
        self.calls = []

    def update_output(self, **kw):
        self.calls.append(kw)


class _LayoutDI:
    def set_hyperstack_layout(self, **layout):
        self.layout = layout


def _logic(channels, outputs, planes=1, z_step=1.0, inputs=None, **params):
    from core.logic.BaseClosedLoopLogic import BaseClosedLoopLogic
    clef_cli  # ensure core import side effects
    from core.utils.plugin_discovery import import_plugins_from
    import_plugins_from(REPO / "apps" / "logic")
    cls = BaseClosedLoopLogic.get_class("channel_sequence_logic")
    outputs = {"z": _Out({"num_z_planes": planes, "z_step_size_um": z_step}), **outputs}
    config = {"channels": channels, "z_stage_output_name": "z", **params}
    if inputs is None:
        inputs = {"cam": types.SimpleNamespace(data_interface=_LayoutDI())}
    return cls(name="seq", config=config, output_devices=outputs, input_devices=inputs)


class TestChannelSequenceLogic:

    def test_emits_next_channel_after_each_block(self):
        outs = {"preset": _Out()}
        chans = [{"name": n, "output_updates": {"preset": {"preset": n}}} for n in "ABC"]
        logic = _logic(chans, outs, planes=3)
        logic.initialize_model()
        assert outs["preset"].calls == [{"preset": "A"}]

        emitted = []
        for _ in range(9):
            logic.process_sample(None)
            emitted.append(logic.check_logic())
        assert emitted == [None, None, {"preset": {"preset": "B"}},
                           None, None, {"preset": {"preset": "C"}},
                           None, None, None]

    def test_frames_per_channel_and_z_step_from_stage(self):
        logic = _logic([{"name": "A"}], {}, planes=7, z_step=0.75)
        assert logic.frames_per_channel == 7
        assert logic.z_step_um == 0.75

    def test_unknown_z_stage_raises(self):
        with pytest.raises(ValueError, match="must name a device"):
            _logic([{"name": "A"}], {}, z_stage_output_name="nope")

    def test_unknown_output_device_raises(self):
        with pytest.raises(ValueError, match="not in io_parameters"):
            _logic([{"name": "A", "output_updates": {"nope": {}}}], {})

    def test_duplicate_channel_names_raise(self):
        with pytest.raises(ValueError, match="duplicate"):
            _logic([{"name": "A"}, {"name": "A"}], {})

    def test_missing_camera_raises(self):
        with pytest.raises(ValueError, match="input_device_names"):
            _logic([{"name": "A"}], {}, inputs={})

    def test_camera_without_layout_data_interface_raises(self):
        cam = types.SimpleNamespace(data_interface=object())
        with pytest.raises(ValueError, match="multichannel_zstack_data_interface"):
            _logic([{"name": "A"}], {}, inputs={"cam": cam})


# ---------------------------------------------------------------------------
# multichannel_zstack_data_interface
# ---------------------------------------------------------------------------

def _di():
    from core.io.input_device.BaseDataInterface import BaseDataInterface
    from core.utils.plugin_discovery import import_plugins_from
    import_plugins_from(REPO / "apps" / "io" / "input_device")
    dev = types.SimpleNamespace(height=2, width=3)
    return BaseDataInterface.get_class("multichannel_zstack_data_interface")(input_device=dev)


class TestMultichannelZStackDataInterface:

    def test_falls_back_to_raw_stack_on_frame_count_mismatch(self, tmp_path):
        di = _di()
        di.configure_sampling(num_samples=5)
        di.set_hyperstack_layout(["a", "b"], channel_colors=["red", "green"], z_planes=3, z_step_um=1)
        for i in range(5):
            di.store_input(np.full((2, 3), i, dtype=np.uint16))
        di.save_data(filepath=tmp_path / "x")
        assert tf.imread(tmp_path / "x.tiff").shape == (5, 2, 3)

    def test_rgb_and_default_colors(self, tmp_path):
        di = _di()
        di.configure_sampling(num_samples=2)
        di.set_hyperstack_layout(["a", "b"], channel_colors=[[1, 0.5, 0], None], z_planes=1, z_step_um=2)
        for i in range(2):
            di.store_input(np.full((2, 3), i, dtype=np.uint16))
        di.save_data(filepath=tmp_path / "y")
        with tf.TiffFile(tmp_path / "y.tiff") as t:
            luts = t.imagej_metadata["LUTs"]
        assert tuple(luts[0][:, 255]) == (255, 127, 0)
        assert tuple(luts[1][:, 255]) == (255, 255, 255)  # unset -> white

    def test_bad_color_rejected_at_layout_time(self):
        with pytest.raises(ValueError, match="Unknown color"):
            _di().set_hyperstack_layout(["a"], channel_colors=["chartreuse"], z_planes=1, z_step_um=1)


# ---------------------------------------------------------------------------
# Output devices
# ---------------------------------------------------------------------------

def _connect(dev):
    """Connect a device the way IOManager.connect() does."""
    dev.connect(); dev.save_state(); dev.configure()


def _out_cls(key):
    from core.io.output_device.BaseOutputDevice import BaseOutputDevice
    from core.utils.plugin_discovery import import_plugins_from
    import_plugins_from(REPO / "apps" / "io" / "output_device")
    return BaseOutputDevice.get_class(key)


class TestOutputDevices:

    def test_dac_default_still_zeroes_on_configure_and_close(self, fake_core):
        dev = _out_cls("mm_dac_lightsource")("l", {"dac_device": "DAC488"})
        _connect(dev)
        assert fake_core.props[("DAC488", "Volts")] == 0.0
        dev.update_output(intensity=9)  # clamped
        assert fake_core.props[("DAC488", "Volts")] == 3.5
        dev.close()
        assert fake_core.props[("DAC488", "Volts")] == 0.0

    def test_config_group_restores_previous_preset(self, fake_core):
        dev = _out_cls("mm_config_group")("c", {"config_group": "Channel", "initial_preset": "561"})
        _connect(dev)
        assert fake_core.configs["Channel"] == "561"
        dev.update_output(preset="405")
        assert dev.get_metadata()["previous_preset"] == "488"
        dev.restore_state()
        assert fake_core.configs["Channel"] == "488"

    def test_config_group_skips_restore_when_preset_blank(self, fake_core):
        fake_core.configs["Channel"] = ""
        dev = _out_cls("mm_config_group")("c", {"config_group": "Channel"})
        _connect(dev)
        dev.update_output(preset="405")
        dev.restore_state()
        assert fake_core.configs["Channel"] == "405"

    def test_config_group_missing_group_raises_before_hardware(self):
        with pytest.raises(ValueError, match="requires 'config_group'"):
            _out_cls("mm_config_group")("c", {})

    def test_config_group_missing_preset_kwarg_raises(self, fake_core):
        dev = _out_cls("mm_config_group")("c", {"config_group": "Channel"})
        _connect(dev)
        with pytest.raises(KeyError, match="preset"):
            dev.update_output(presets="405")

    def test_config_group_int_preset_from_yaml_becomes_str(self, fake_core):
        dev = _out_cls("mm_config_group")("c", {"config_group": "Channel"})
        _connect(dev)
        dev.update_output(preset=405)
        assert fake_core.configs["Channel"] == "405"

    def test_camera_exposure_restores_previous_exposure(self, fake_core):
        dev = _out_cls("mm_camera_exposure")("e", {})
        _connect(dev)
        dev.update_output(exposure_ms=150)
        assert fake_core.exposure == 150.0
        dev.restore_state()
        assert fake_core.exposure == 20.0

    def test_camera_exposure_missing_kwarg_raises(self, fake_core):
        dev = _out_cls("mm_camera_exposure")("e", {})
        _connect(dev)
        with pytest.raises(KeyError, match="exposure_ms"):
            dev.update_output(exposure=150)

    def test_stage_live_ttl_sequence_unchanged(self, fake_core):
        fake_core.prop_seq_running["TTL1-8"] = False
        dev = _out_cls("micromanager_stage")(
            "z", {"num_z_planes": 3, "z_step_size_um": 1, "ttl_device": "TTL1-8", "ttl_state": "18"})
        _connect(dev)
        assert fake_core.prop_seq_running["TTL1-8"] is True
