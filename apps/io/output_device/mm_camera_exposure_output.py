"""
Micro-Manager camera exposure output device for CLEF.

Sets the active camera's exposure via ``mmc.setExposure``. Lets a logic
algorithm change exposure mid-session (e.g. per channel in a multichannel
structural scan). Restores the pre-session exposure on close.

Instantiates its own pycromanager Core object.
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
        self._restore_on_close = True

    def connect(self):
        from pycromanager import Core
        self.mmc = Core(convert_camel_case=False)
        logger.info(f"MMCameraExposureOutput '{self.name}' connected to pycromanager Core")

    def configure(self):
        cfg = self.config
        self._restore_on_close = bool(cfg.get("restore_on_close", True))
        self._previous_exposure_ms = float(self.mmc.getExposure())

        initial = cfg.get("initial_exposure_ms")
        if initial is not None:
            self.mmc.setExposure(float(initial))

        logger.info(
            f"MMCameraExposureOutput '{self.name}' configured: "
            f"previous={self._previous_exposure_ms} ms, initial={initial}"
        )

    def _update_output(self, **kwargs):
        """Set exposure.

        Keyword Args:
            exposure_ms: float, camera exposure in milliseconds.
        """
        exposure_ms = kwargs.get("exposure_ms")
        if exposure_ms is None:
            logger.warning(f"{self.name}: update_output called without 'exposure_ms', ignoring")
            return
        self.mmc.setExposure(float(exposure_ms))
        logger.debug(f"{self.name}: exposure -> {exposure_ms} ms")

    def get_metadata(self) -> Dict[str, Any]:
        md = super().get_metadata()
        md["previous_exposure_ms"] = self._previous_exposure_ms
        return md

    def close(self):
        if self.mmc is not None and self._restore_on_close and self._previous_exposure_ms is not None:
            try:
                self.mmc.setExposure(self._previous_exposure_ms)
                logger.info(f"{self.name}: restored exposure -> {self._previous_exposure_ms} ms")
            except Exception as e:
                logger.warning(f"{self.name}: could not restore exposure: {e}")
        logger.info(f"MMCameraExposureOutput '{self.name}' closed")
