"""
IOManager for CLEF.

Responsible for:
1. Scanning the io/ folders of the apps directories (CLEF's apps/ and any
   added with CLEF_APPS_PATH or --apps-dir) to discover device subclasses
2. Instantiating input and output devices from IOConfig
3. Providing access to device instances by name
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from core.io.input_device.BaseInputDevice import BaseInputDevice
from core.io.input_device.BaseDataInterface import BaseDataInterface
from core.io.output_device.BaseOutputDevice import BaseOutputDevice
from core.config.config_manager import ConfigManager
from core.utils.apps_dirs import resolve_apps_dirs
from core.utils.plugin_discovery import import_plugins_from

logger = logging.getLogger(__name__)

# CLEF's built-in device modules
APPS_IO_DIR = Path(__file__).resolve().parent.parent.parent / "apps" / "io"


class IOManager:
    """Loads device plugins from the apps directories and instantiates devices from config.

    apps_dirs: apps directories to load io/ from. Default: resolve_apps_dirs(),
        i.e. CLEF's apps/ plus CLEF_APPS_PATH.
    apps_io_dir: load only this io/ directory instead (used by tests).
    """

    def __init__(
        self,
        config_manager: ConfigManager,
        apps_io_dir: Optional[Path] = None,
        apps_dirs: Optional[Sequence[Path]] = None,
    ):
        self.config_manager = config_manager
        self.io_config = config_manager.io_config
        if apps_io_dir is not None:
            self.apps_io_dirs: List[Path] = [Path(apps_io_dir)]
        else:
            if apps_dirs is None:
                apps_dirs = resolve_apps_dirs()
            self.apps_io_dirs = [Path(d) / "io" for d in apps_dirs]

        self.input_devices: Dict[str, BaseInputDevice] = {}
        self.output_devices: Dict[str, BaseOutputDevice] = {}
        self.data_interfaces: Dict[str, BaseDataInterface] = {}

        self._discover_plugins()
        self._instantiate_devices()

    # ------------------------------------------------------------------
    # Plugin discovery
    # ------------------------------------------------------------------

    def _discover_plugins(self):
        """Import all .py modules in each io/input_device and io/output_device."""
        for io_dir in self.apps_io_dirs:
            self._import_modules_from(io_dir / "input_device")
            self._import_modules_from(io_dir / "output_device")

    @staticmethod
    def _import_modules_from(directory: Path):
        """Import all .py files in a directory to trigger __init_subclass__ registration."""
        import_plugins_from(directory)

    # ------------------------------------------------------------------
    # Device instantiation
    # ------------------------------------------------------------------

    def _instantiate_devices(self):
        """Create device instances from config entries."""
        for dev_cfg in self.io_config.input_devices:
            device = self._create_input_device(dev_cfg, io_manager=self)
            self.input_devices[device.name] = device

            # Wire up data interface
            di = self._create_data_interface(dev_cfg, device)
            device.data_interface = di
            self.data_interfaces[device.name] = di

        for dev_cfg in self.io_config.output_devices:
            device = self._create_output_device(dev_cfg, io_manager=self)
            self.output_devices[device.name] = device

    @staticmethod
    def _create_data_interface(dev_cfg, device: BaseInputDevice) -> BaseDataInterface:
        di_class_key = dev_cfg.data_interface_class
        if not di_class_key:
            logger.info(f"No data_interface_class for '{device.name}', using BaseDataInterface")
            return BaseDataInterface(input_device=device)

        cls = BaseDataInterface.get_class(di_class_key)
        config = dev_cfg.data_interface_parameters if dev_cfg.data_interface_parameters else {}
        logger.info(f"Creating data interface for '{device.name}' (class={di_class_key})")
        return cls(input_device=device, config=config)

    @staticmethod
    def _create_input_device(dev_cfg, io_manager=None) -> BaseInputDevice:
        device_class_key = dev_cfg.input_device_class
        name = dev_cfg.input_device_name or "unnamed_input"
        params = dev_cfg.input_device_parameters

        if device_class_key is None:
            logger.info(f"No input_device_class for '{name}', using BaseInputDevice")
            return BaseInputDevice(name=name, config=params, io_manager=io_manager)

        cls = BaseInputDevice.get_class(device_class_key)
        logger.info(f"Creating input device '{name}' (class={device_class_key})")
        return cls(name=name, config=params, io_manager=io_manager)

    @staticmethod
    def _create_output_device(dev_cfg, io_manager=None) -> BaseOutputDevice:
        device_class_key = dev_cfg.output_device_class
        name = dev_cfg.output_device_name or "unnamed_output"
        params = dev_cfg.output_device_parameters

        if device_class_key is None:
            logger.info(f"No output_device_class for '{name}', using BaseOutputDevice")
            return BaseOutputDevice(name=name, config=params, io_manager=io_manager)

        cls = BaseOutputDevice.get_class(device_class_key)
        logger.info(f"Creating output device '{name}' (class={device_class_key})")
        return cls(name=name, config=params, io_manager=io_manager)

    # ------------------------------------------------------------------
    # Device access
    # ------------------------------------------------------------------

    def get_input_device(self, name: str) -> BaseInputDevice:
        """Get an input device by name."""
        if name not in self.input_devices:
            available = list(self.input_devices.keys())
            raise KeyError(f"No input device named '{name}'. Available: {available}")
        return self.input_devices[name]

    def get_output_device(self, name: str) -> BaseOutputDevice:
        """Get an output device by name."""
        if name not in self.output_devices:
            available = list(self.output_devices.keys())
            raise KeyError(f"No output device named '{name}'. Available: {available}")
        return self.output_devices[name]

    # ------------------------------------------------------------------
    # Input / Output
    # ------------------------------------------------------------------

    def update_input(self):
        """Poll all data interfaces: get_input then store_input."""
        for di in self.data_interfaces.values():
            sample = di.get_input()
            di.store_input(sample)

    @property
    def input_stores(self) -> Dict[str, Any]:
        """Collect input_store from each data interface, keyed by device name."""
        return {name: di.input_store for name, di in self.data_interfaces.items()}

    def update_output(self, **kwargs):
        """Update output devices. Keys are device names, values are kwarg dicts.

        Logs critical and skips if a device name is not found.
        """
        for device_name, device_kwargs in kwargs.items():
            if device_name not in self.output_devices:
                available = list(self.output_devices.keys())
                logger.critical(
                    f"No output device named '{device_name}'. Available: {available}"
                )
                continue
            self.output_devices[device_name].update_output(**device_kwargs)

    def save_data(self, name: Optional[str] = None, **kwargs):
        """Save data from input device(s). If name given, save only that one; otherwise all."""
        session_cfg = self.config_manager.session_config
        data_dir = Path(session_cfg.sample_data_dir) if session_cfg else Path("./data")
        data_dir.mkdir(parents=True, exist_ok=True)
        prefix = kwargs.pop("prefix", "")

        if name is not None:
            if name not in self.input_devices:
                available = list(self.input_devices.keys())
                raise KeyError(f"No input device named '{name}'. Available: {available}")
            filepath = data_dir / f"{prefix}{name}"
            self.input_devices[name].save_data(filepath=filepath, **kwargs)
            return
        for dev_name, dev in self.input_devices.items():
            filepath = data_dir / f"{prefix}{dev_name}"
            dev.save_data(filepath=filepath, **kwargs)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self, name: Optional[str] = None):
        """Connect devices. If name is given, connect only that device; otherwise
        connect all, saving each device's pre-session state before configuring it."""
        if name is not None:
            self._get_device(name).connect()
            return
        for dev in self.input_devices.values():
            dev.connect()
            dev.save_state()
            dev.configure()
        for dev in self.output_devices.values():
            dev.connect()
            dev.save_state()
            dev.configure()

        # Configure data interfaces after all devices are connected
        self._configure_data_interfaces()

    def _configure_data_interfaces(self):
        """Call configure_sampling on each data interface with session parameters."""
        session_cfg = self.config_manager.session_config
        session_params = {}
        if session_cfg is not None:
            session_params = getattr(session_cfg, "session_parameters", {}) or {}

        num_samples = session_params.get("num_samples", 0)
        save_samples = session_params.get("save_samples", False)

        for name, di in self.data_interfaces.items():
            di.configure_sampling(num_samples=num_samples, save_samples=save_samples)

    def close(self, name: Optional[str] = None):
        """Close devices. If name is given, close only that device; otherwise close
        all. Each device restores its pre-session state before it closes.

        Output devices close in reverse order: a device's saved state includes
        changes made by the devices configured before it, so it must be restored
        before theirs."""
        if name is not None:
            dev = self._get_device(name)
            dev.restore_state()
            dev.close()
            return
        for dev in self.input_devices.values():
            dev.restore_state()
            dev.close()
        for dev in reversed(self.output_devices.values()):
            dev.restore_state()
            dev.close()

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def get_metadata(self) -> dict:
        """Get metadata about the IOManager and all devices."""
        return {
            "input_devices": {
                name: dev.get_metadata() if hasattr(dev, "get_metadata") else {"name": name}
                for name, dev in self.input_devices.items()
            },
            "output_devices": {
                name: dev.get_metadata() if hasattr(dev, "get_metadata") else {"name": name}
                for name, dev in self.output_devices.items()
            },
        }

    def _get_device(self, name: str):
        """Look up a device by name across both input and output devices."""
        if name in self.input_devices:
            return self.input_devices[name]
        if name in self.output_devices:
            return self.output_devices[name]
        available = list(self.input_devices.keys()) + list(self.output_devices.keys())
        raise KeyError(f"No device named '{name}'. Available: {available}")
