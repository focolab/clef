"""
Micro-Manager camera exposure output device for CLEF.

Sets the active camera's exposure, so a logic plugin can change it mid-session
(e.g. per channel in a multichannel scan). Restores the pre-session exposure
on close.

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
        self._previous_exposure_ms: Optional[float] = None

    def connect(self):
        from pycromanager import Core
        self.mmc = Core(convert_camel_case=False)
        logger.info(f"MMCameraExposureOutput '{self.name}' connected to pycromanager Core")

    def configure(self):
        # Remember the pre-session exposure so close() can put it back
        self._previous_exposure_ms = float(self.mmc.getExposure())
        logger.info(
            f"MMCameraExposureOutput '{self.name}' configured: "
            f"previous={self._previous_exposure_ms} ms"
        )

    def _update_output(self, **kwargs):
        """Set exposure to kwargs["exposure_ms"]. A missing 'exposure_ms' raises KeyError."""
        exposure_ms = float(kwargs["exposure_ms"])
        self.mmc.setExposure(exposure_ms)
        logger.debug(f"{self.name}: exposure -> {exposure_ms} ms")

    def get_metadata(self) -> Dict[str, Any]:
        md = super().get_metadata()
        md["previous_exposure_ms"] = self._previous_exposure_ms
        return md

    def close(self):
        if self.mmc is not None and self._previous_exposure_ms is not None:
            try:
                self.mmc.setExposure(self._previous_exposure_ms)
                logger.info(f"{self.name}: restored exposure -> {self._previous_exposure_ms} ms")
            except Exception as e:
                logger.warning(f"{self.name}: could not restore exposure: {e}")
        logger.info(f"MMCameraExposureOutput '{self.name}' closed")
