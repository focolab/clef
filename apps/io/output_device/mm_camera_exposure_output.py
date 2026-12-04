"""
Micro-Manager camera exposure output device for CLEF.

Sets the active camera's exposure, so a logic plugin can change it mid-session
(e.g. per channel in a multichannel scan). Restores the pre-session exposure
via restore_state().

Instantiates its own pycromanager Core object.

output_device_parameters: none

update_output kwargs:
    exposure_ms: float    camera exposure in milliseconds
"""

import logging
from typing import Any, ClassVar, Dict, Optional

from core.io.output_device.BaseOutputDevice import BaseOutputDevice

logger = logging.getLogger(__name__)


class MMCameraExposureOutput(BaseOutputDevice):
    """Output device that sets camera exposure (ms)."""

    device_class: ClassVar[Optional[str]] = "mm_camera_exposure"
    device_type: ClassVar[Optional[str]] = "hardware"

    def __init__(self, name: str, config: Dict[str, Any] | None = None, io_manager: Any = None):
        super().__init__(name, config, io_manager=io_manager)
        self.mmc = None

    def connect(self):
        from pycromanager import Core
        self.mmc = Core(convert_camel_case=False)
        logger.info(f"MMCameraExposureOutput '{self.name}' connected to pycromanager Core")

    def _save_state(self) -> float:
        """Return the pre-session exposure in ms."""
        return float(self.mmc.getExposure())

    def _restore_state(self, state: float):
        """Set the exposure back to its pre-session value."""
        self.mmc.setExposure(state)

    def _update_output(self, **kwargs):
        """Set exposure to kwargs["exposure_ms"]. A missing 'exposure_ms' raises KeyError."""
        exposure_ms = float(kwargs["exposure_ms"])
        self.mmc.setExposure(exposure_ms)
        logger.debug(f"{self.name}: exposure -> {exposure_ms} ms")

    def get_metadata(self) -> Dict[str, Any]:
        md = super().get_metadata()
        md["previous_exposure_ms"] = self._saved_state
        return md

    def close(self):
        logger.info(f"MMCameraExposureOutput '{self.name}' closed")
