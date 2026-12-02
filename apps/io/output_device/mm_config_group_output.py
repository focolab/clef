"""
Micro-Manager config group output device for CLEF.

Sets a Micro-Manager configuration group (e.g. "Channel", "Mightex-Setup")
to a named preset. Useful for filter wheels, dichroic turrets, and TTL
channel presets that are defined in the Micro-Manager hardware config.

Optionally applies an ``initial_preset`` at configure-time (for fixed
hardware constraints that should hold for the whole session) and restores
the preset that was active before the session on close.

Instantiates its own pycromanager Core object.
"""

import logging
from typing import Any, ClassVar, Dict, Optional

from core.io.output_device.BaseOutputDevice import BaseOutputDevice

logger = logging.getLogger(__name__)


class MMConfigGroupOutput(BaseOutputDevice):
    """Output device that switches a Micro-Manager config group preset."""

    device_class: ClassVar[Optional[str]] = "mm_config_group"
    device_type: ClassVar[Optional[str]] = "hardware"

    def __init__(self, name: str, config: Dict[str, Any] | None = None, io_manager: Any = None):
        super().__init__(name, config, io_manager=io_manager)
        self.mmc = None
        self._group: Optional[str] = None
        self._previous_preset: Optional[str] = None
        self._restore_on_close = True
        self.current_preset: Optional[str] = None

    def connect(self):
        from pycromanager import Core
        self.mmc = Core(convert_camel_case=False)
        logger.info(f"MMConfigGroupOutput '{self.name}' connected to pycromanager Core")

    def configure(self):
        cfg = self.config
        self._group = cfg.get("config_group")
        if not self._group:
            raise ValueError(f"mm_config_group '{self.name}' requires 'config_group'")
        self._restore_on_close = bool(cfg.get("restore_on_close", True))

        # Remember the pre-session preset so close() can put it back. Micro-Manager
        # returns "" when the underlying properties don't match any preset; in that
        # case there's nothing meaningful to restore.
        try:
            self._previous_preset = self.mmc.getCurrentConfig(self._group) or None
        except Exception as e:
            logger.warning(f"Could not read current preset of '{self._group}': {e}")
            self._previous_preset = None

        initial_preset = cfg.get("initial_preset")
        if initial_preset is not None:
            self._set_preset(str(initial_preset))

        logger.info(
            f"MMConfigGroupOutput '{self.name}' configured: group={self._group}, "
            f"previous={self._previous_preset!r}, initial={initial_preset!r}"
        )

    def _set_preset(self, preset: str):
        self.mmc.setConfig(self._group, preset)
        self.mmc.waitForConfig(self._group, preset)
        self.current_preset = preset
        logger.debug(f"{self.name}: {self._group} -> {preset}")

    def _update_output(self, **kwargs):
        """Switch preset.

        Keyword Args:
            preset: str, name of the preset within this config group.
        """
        preset = kwargs.get("preset")
        if preset is None:
            logger.warning(f"{self.name}: update_output called without 'preset', ignoring")
            return
        self._set_preset(str(preset))

    def get_metadata(self) -> Dict[str, Any]:
        md = super().get_metadata()
        md.update({
            "config_group": self._group,
            "previous_preset": self._previous_preset,
            "final_preset": self.current_preset,
        })
        return md

    def close(self):
        if self.mmc is not None and self._restore_on_close and self._previous_preset:
            try:
                self._set_preset(self._previous_preset)
                logger.info(f"{self.name}: restored {self._group} -> {self._previous_preset}")
            except Exception as e:
                logger.warning(f"{self.name}: could not restore {self._group}: {e}")
        logger.info(f"MMConfigGroupOutput '{self.name}' closed")
