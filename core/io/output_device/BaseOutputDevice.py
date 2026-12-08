"""
Base class for all output devices in CLEF.

Subclasses must set `device_class` to a unique string that matches
the `output_device_class` field in the IO config YAML.  Registration
happens automatically via __init_subclass__.

The base class is fully instantiable with no-op implementations,
acting as a dummy device by default.
"""

import logging
from typing import ClassVar, Dict, Optional, Type, Any

from core.utils.event_log import EventLog
from core.utils.registry import register_class

logger = logging.getLogger(__name__)


class BaseOutputDevice:
    """Base class for output devices. All methods are no-ops by default."""

    # --- registry --------------------------------------------------------
    _registry: ClassVar[Dict[str, Type["BaseOutputDevice"]]] = {}

    device_class: ClassVar[Optional[str]] = "base_output_device"
    device_type: ClassVar[Optional[str]] = "base"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.device_class is not None:
            register_class(BaseOutputDevice._registry, cls.device_class, cls, "Output device")
            logger.debug(f"Registered output device: {cls.device_class} -> {cls.__name__}")

    @classmethod
    def get_class(cls, device_class: str) -> Type["BaseOutputDevice"]:
        """Look up a registered output device class by its device_class key."""
        if device_class not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(
                f"Unknown output device class: '{device_class}'. "
                f"Available: {available}"
            )
        return cls._registry[device_class]

    @classmethod
    def list_registered(cls) -> list[str]:
        """Return all registered device_class keys."""
        return list(cls._registry.keys())

    # --- lifecycle -------------------------------------------------------

    def __init__(self, name: str, config: Dict[str, Any] | None = None, io_manager: Any = None):
        """
        Args:
            name: Instance name from config (output_device_name).
            config: The output_device_parameters dict from config.
            io_manager: Optional reference to the IOManager that owns this device.
        """
        self.name = name
        self.config = config or {}
        self.io_manager = io_manager
        self.event_log = EventLog()
        self._saved_state: Any = None

    def connect(self):
        """Connect to the output device."""
        pass

    def save_state(self):
        """Remember the device's pre-session state so restore_state() can put it back.

        Called by IOManager.connect() after connect() and before configure().
        Subclasses should override ``_save_state()`` instead of this method.
        """
        self._saved_state = self._save_state()

    def _save_state(self) -> Any:
        """Override this to return the state that configure() and update_output()
        will change. Return None if there is nothing to restore.

        If the state is a dict of update_output() kwargs (e.g. {"exposure_ms": 20.0}),
        the default ``_restore_state()`` applies it, so no override is needed.
        """
        return None

    def configure(self):
        """Configure the output device."""
        pass

    def update_output(self, **kwargs):
        """Update the output device, then auto-record the event.

        Subclasses should override ``_update_output()`` instead of this method.
        """
        self._update_output(**kwargs)
        self.event_log.record(kwargs)

    def _update_output(self, **kwargs):
        """Override this to handle output. Called by ``update_output()``."""
        pass

    def get_metadata(self) -> Dict[str, Any]:
        """Get metadata about this output device."""
        return {
            "name": self.name,
            "device_class": self.device_class,
            "event_log": self.event_log.to_dict(),
        }

    def restore_state(self):
        """Put back the state saved by save_state(), so the next session starts
        from the same hardware state.

        Called by IOManager.close() before close(). Skipped if nothing was saved
        (e.g. connect() failed before save_state() ran). A failure is logged,
        not raised, so the remaining devices still restore and close.
        Subclasses should override ``_restore_state()`` instead of this method.
        """
        if self._saved_state is None:
            return
        try:
            self._restore_state(self._saved_state)
            logger.info(f"{self.name}: restored pre-session state")
        except Exception as e:
            logger.warning(f"{self.name}: could not restore pre-session state: {e}")
        self._saved_state = None

    def _restore_state(self, state: Any):
        """Apply the state returned by ``_save_state()``.

        By default, passes it to ``_update_output()`` as kwargs (not to
        update_output(), so the restore isn't recorded as an output event).
        Override this when the state isn't update_output() kwargs.
        """
        self._update_output(**state)

    def close(self):
        """Close the connection to the output device."""
        pass


# __init_subclass__ doesn't fire for the class it's defined on,
# so register the base class manually.
BaseOutputDevice._registry[BaseOutputDevice.device_class] = BaseOutputDevice
