"""Tests for MicroManagerCameraInput auto-start and strobed acquisition."""

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import numpy as np
import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[2].parent))

# Mock pycromanager before importing the module
sys.modules["pycromanager"] = MagicMock()

from apps.io.input_device.micromanager_camera_input import MicroManagerCameraInput


def _make_camera(strobed=False, interval_ms=50.0):
    """Create a MicroManagerCameraInput with a mock mmc."""
    config = {
        "device_properties": {},
        "use_strobed_acquisition": strobed,
        "strobe_inter_frame_interval_ms": interval_ms,
    }
    cam = MicroManagerCameraInput(name="test_cam", config=config)
    cam.mmc = MagicMock()
    cam.width = 4
    cam.height = 4
    cam._strobed = strobed
    cam._strobe_interval_s = interval_ms / 1000.0
    return cam


class TestAutoStartAcquisition:
    """_get_input should call start_acquisition on first invocation."""

    def test_auto_starts_continuous(self):
        cam = _make_camera(strobed=False)
        assert cam._acquiring is False

        # First call returns 0 (buffer empty after start), second returns 1
        cam.mmc.getRemainingImageCount.side_effect = [0, 1]
        cam.mmc.popNextImage.return_value = np.zeros((4, 4), dtype=np.uint16)

        result = cam._get_input()

        assert cam._acquiring is True
        cam.mmc.startContinuousSequenceAcquisition.assert_called_once_with(0)
        assert result is not None
        assert result.shape == (4, 4)

    def test_auto_starts_strobed(self):
        cam = _make_camera(strobed=True, interval_ms=1.0)
        assert cam._acquiring is False

        cam.mmc.getImage.return_value = np.zeros((4, 4), dtype=np.uint16)

        result = cam._get_input()

        assert cam._acquiring is True
        # snapImage called once in _get_input (start no longer snaps)
        cam.mmc.snapImage.assert_called_once()
        assert result is not None


class TestStrobedAcquisition:
    """Strobed mode: wait → snapImage → getImage."""

    def test_strobed_snap_before_get(self):
        cam = _make_camera(strobed=True, interval_ms=1.0)
        cam._acquiring = True
        cam._next_snap_time = time.perf_counter()

        cam.mmc.getImage.return_value = np.zeros((4, 4), dtype=np.uint16)

        img = cam._get_input()

        # snapImage must be called before getImage
        assert cam.mmc.snapImage.call_count == 1
        assert cam.mmc.getImage.call_count == 1
        assert img.shape == (4, 4)
        assert img.dtype == np.uint16

    def test_strobed_does_not_use_circular_buffer(self):
        cam = _make_camera(strobed=True, interval_ms=1.0)
        cam._acquiring = True
        cam._next_snap_time = time.perf_counter()

        cam.mmc.getImage.return_value = np.zeros((4, 4), dtype=np.uint16)
        cam._get_input()

        cam.mmc.popNextImage.assert_not_called()
        cam.mmc.getRemainingImageCount.assert_not_called()

    def test_strobed_advances_next_snap_time(self):
        cam = _make_camera(strobed=True, interval_ms=100.0)
        cam._acquiring = True
        t0 = time.perf_counter()
        cam._next_snap_time = t0

        cam.mmc.getImage.return_value = np.zeros((4, 4), dtype=np.uint16)
        cam._get_input()

        assert cam._next_snap_time == pytest.approx(t0 + 0.1, abs=0.001)

    def test_strobed_zero_interval_snaps_without_pacing(self, caplog):
        """Interval 0 snaps back-to-back: no sleep and no 'missed interval' warning."""
        cam = _make_camera(strobed=True, interval_ms=0)
        cam._acquiring = True
        cam._next_snap_time = time.perf_counter() - 1.0  # far behind schedule

        cam.mmc.getImage.return_value = np.zeros((4, 4), dtype=np.uint16)
        with patch("time.sleep") as sleep, caplog.at_level("WARNING"):
            for _ in range(3):
                cam._get_input()

        sleep.assert_not_called()
        assert "missed interval" not in caplog.text
        assert cam.mmc.snapImage.call_count == 3

    def test_strobed_stop_does_not_call_stop_sequence(self):
        cam = _make_camera(strobed=True)
        cam._acquiring = True

        cam.stop_acquisition()

        cam.mmc.stopSequenceAcquisition.assert_not_called()
        assert cam._acquiring is False

    def test_continuous_stop_calls_stop_sequence(self):
        cam = _make_camera(strobed=False)
        cam._acquiring = True

        cam.stop_acquisition()

        cam.mmc.stopSequenceAcquisition.assert_called_once()


class TestContinuousAcquisition:
    """Continuous mode spin-waits for buffer."""

    def test_spin_waits_for_image(self):
        cam = _make_camera(strobed=False)
        cam._acquiring = True
        # Returns 0 twice then 1 — spin-wait then succeed
        cam.mmc.getRemainingImageCount.side_effect = [0, 0, 1]
        cam.mmc.popNextImage.return_value = np.zeros((4, 4), dtype=np.uint16)

        img = cam._get_input()

        assert img.shape == (4, 4)
        assert cam.mmc.getRemainingImageCount.call_count == 3
        cam.mmc.popNextImage.assert_called_once()

    def test_start_clears_buffer(self):
        cam = _make_camera(strobed=False)
        cam.start_acquisition()

        cam.mmc.stopSequenceAcquisition.assert_called_once()
        cam.mmc.clearCircularBuffer.assert_called_once()
        cam.mmc.startContinuousSequenceAcquisition.assert_called_once_with(0)


class TestStateRestore:
    """_save_state/_restore_state put back the camera properties and ROI."""

    def _camera_with_props(self, device_properties):
        cam = _make_camera()
        cam.config["device_properties"] = device_properties
        cam.mmc.getCameraDevice.return_value = "Cam"
        roi = MagicMock()
        roi.getX.return_value, roi.getY.return_value = 0, 0
        roi.getWidth.return_value, roi.getHeight.return_value = 2048, 2048
        cam.mmc.getROI.return_value = roi
        return cam

    def test_saves_configured_properties_and_roi(self):
        cam = self._camera_with_props({"Binning": "2x2"})
        cam.mmc.getProperty.return_value = "1x1"

        state = cam._save_state()

        cam.mmc.getProperty.assert_called_once_with("Cam", "Binning")
        assert state == {"properties": {"Binning": "1x1"}, "roi": (0, 0, 2048, 2048)}

    def test_skips_unreadable_property(self):
        cam = self._camera_with_props({"NoSuchProp": "x"})
        cam.mmc.getProperty.side_effect = RuntimeError("no property")

        state = cam._save_state()

        assert state["properties"] == {}

    def test_restore_stops_acquisition_then_sets_properties_then_roi(self):
        cam = self._camera_with_props({})
        cam._acquiring = True

        cam._restore_state({"properties": {"Binning": "1x1"}, "roi": (0, 0, 2048, 2048)})

        names = [c[0] for c in cam.mmc.method_calls]
        assert names.index("stopSequenceAcquisition") < names.index("setProperty")
        assert names.index("setProperty") < names.index("setROI")
        cam.mmc.setProperty.assert_called_once_with("Cam", "Binning", "1x1")
        cam.mmc.setROI.assert_called_once_with(0, 0, 2048, 2048)
        assert cam._acquiring is False

    def test_saves_roi_when_device_properties_is_empty_yaml_key(self):
        # A bare "device_properties:" key in YAML loads as None
        cam = self._camera_with_props(None)

        state = cam._save_state()

        assert state == {"properties": {}, "roi": (0, 0, 2048, 2048)}
