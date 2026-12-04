"""
Micro-Manager config group output device for CLEF.

Switches a Micro-Manager config group (e.g. "Channel", "Mightex-Setup") to one
of the presets defined in the Micro-Manager hardware config. Restores the
preset that was active before the session via restore_state().

Instantiates its own pycromanager Core object.

output_device_parameters:
    config_group: str     Micro-Manager config group, e.g. "Channel"
    initial_preset: str   optional; preset applied in configure() and held all
                          session, e.g. a fixed hardware constraint

update_output kwargs:
    preset: str           preset to switch to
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
        self._group: Optional[str] = self.config.get("config_group")
        if not self._group:
            raise ValueError(f"mm_config_group '{self.name}' requires 'config_group'")
        self._current_preset: Optional[str] = None

    def connect(self):
        from pycromanager import Core
        self.mmc = Core(convert_camel_case=False)
        logger.info(f"MMConfigGroupOutput '{self.name}' connected to pycromanager Core")

    def _save_state(self) -> Optional[Dict[str, str]]:
        """Return the pre-session preset as update_output() kwargs, which the
        default _restore_state() applies.

        Micro-Manager returns "" when the current properties don't match any
        preset, leaving nothing to restore. An unknown config_group raises here.
        """
        preset = self.mmc.getCurrentConfig(self._group)
        return {"preset": preset} if preset else None

    def configure(self):
        initial_preset = self.config.get("initial_preset")
        if initial_preset is not None:
            self._set_preset(initial_preset)

        logger.info(
            f"MMConfigGroupOutput '{self.name}' configured: group={self._group}, "
            f"previous={self._previous_preset()!r}, initial={initial_preset!r}"
        )

    def _previous_preset(self) -> Optional[str]:
        return (self._saved_state or {}).get("preset")

    def _set_preset(self, preset: Any):
        # YAML reads an unquoted preset like 405 as an int; Micro-Manager wants a str
        preset = str(preset)
        self.mmc.setConfig(self._group, preset)
        self.mmc.waitForConfig(self._group, preset)
        self._current_preset = preset
        logger.debug(f"{self.name}: {self._group} -> {preset}")

    def _update_output(self, **kwargs):
        """Switch to kwargs["preset"]. A missing 'preset' raises KeyError."""
        self._set_preset(kwargs["preset"])

    def get_metadata(self) -> Dict[str, Any]:
        md = super().get_metadata()
        md.update({
            "config_group": self._group,
            "previous_preset": self._previous_preset(),
            "final_preset": self._current_preset,
        })
        return md

    def close(self):
        logger.info(f"MMConfigGroupOutput '{self.name}' closed")
