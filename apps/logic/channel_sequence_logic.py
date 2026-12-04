"""
Channel sequence logic for CLEF.

Acquires a multichannel z-scan one channel at a time. For each channel, the
logic sets that channel's hardware (e.g. Channel preset, camera exposure, laser
power), then the camera takes one frame per z-plane while the z stage steps
through its positions. With 4 channels and 40 z-planes (160 frames):

    frames   0-39    channel 0
    frames  40-79    channel 1
    frames  80-119   channel 2
    frames 120-159   channel 3

How it steps through the channels:
  1. initialize_model() applies channel 0's output_updates before the first frame.
  2. process_sample() counts each frame.
  3. After a channel's last frame, _check_logic() returns the next channel's
     output_updates, and IOManager.update_output() applies them before the
     next frame.

logic_parameters:
    z_stage_output_name: str      the z stage output device (micromanager_stage);
                                  its num_z_planes sets frames per channel and
                                  its z_step_size_um the saved z spacing
    channels: list, in acquisition order, each with
        name: str                 label saved in the TIFF and metadata
        color: str | [r, g, b]    TIFF pseudocolor (optional, default white)
        output_updates: dict      {output_device_name: update_output kwargs},
                                  e.g. {camera_exposure: {exposure_ms: 150}}

io_parameters:
    input_device_names: [camera]  the camera
    output_device_names: [...]    the z stage and every device in output_updates
"""

import copy
import logging
from typing import Any, ClassVar, Dict, List, Optional, Tuple

from core.logic.BaseClosedLoopLogic import BaseClosedLoopLogic

logger = logging.getLogger(__name__)


class ChannelSequenceLogic(BaseClosedLoopLogic):
    """Sequences output-device states, holding each for N frames."""

    logic_class: ClassVar[Optional[str]] = "channel_sequence_logic"

    def __init__(
        self, name: str, config: Dict[str, Any] | None = None, *args, **kwargs
    ):
        super().__init__(name, config, *args, **kwargs)

        cfg = self.config
        self.channels: List[Dict[str, Any]] = list(cfg.get("channels") or [])
        self.frames_per_channel, self.z_step_um = self._read_z_stage()
        self.total_frames = self.frames_per_channel * len(self.channels)
        self.input_device_name = next(iter(self.input_devices), None)

        self.frame_count = 0

        self._validate()

    # ------------------------------------------------------------------
    # Config resolution / validation
    # ------------------------------------------------------------------

    def _read_z_stage(self) -> Tuple[int, float]:
        """Return (frames per channel, z step in um) from the z stage's config.

        Reading them from the stage keeps each channel's frames aligned with
        the stage's ring buffer of z positions. Defaults match the stage's.
        """
        stage_name = self.config.get("z_stage_output_name")
        if stage_name not in self.output_devices:
            raise ValueError(
                f"{self.name}: z_stage_output_name '{stage_name}' must name a device "
                f"in io_parameters.output_device_names"
            )
        stage_cfg = self.output_devices[stage_name].config
        return int(stage_cfg.get("num_z_planes", 1)), float(
            stage_cfg.get("z_step_size_um", 1.0)
        )

    def _validate(self):
        """Raise ValueError on a bad config. Runs in __init__, before any hardware is touched."""
        # At least one channel
        if not self.channels:
            raise ValueError(f"{self.name}: 'channels' must be a non-empty list")
        # The z stage has at least one plane
        if self.frames_per_channel < 1:
            stage_name = self.config.get("z_stage_output_name")
            raise ValueError(f"{self.name}: {stage_name}.num_z_planes must be >= 1")

        # A camera is listed in io_parameters.input_device_names
        if self.input_device_name is None:
            raise ValueError(
                f"{self.name}: list the camera in io_parameters.input_device_names"
            )
        # The camera's data interface is multichannel_zstack_data_interface
        di = self.input_devices[self.input_device_name].data_interface
        if not hasattr(di, "set_hyperstack_layout"):
            raise ValueError(
                f"{self.name}: input device '{self.input_device_name}' needs "
                f"data_interface_class: multichannel_zstack_data_interface"
            )

        # Every channel has a name
        names = [ch.get("name") for ch in self.channels]
        if not all(names):
            raise ValueError(f"{self.name}: every channel needs a 'name', got {names}")
        # Channel names are unique
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: duplicate channel names in {names}")

        # Every device in a channel's output_updates is in output_device_names
        for ch in self.channels:
            for dev in ch.get("output_updates") or {}:
                if dev not in self.output_devices:
                    raise ValueError(
                        f"{self.name}: channel '{ch['name']}' updates output device '{dev}', "
                        f"which is not in io_parameters.output_device_names "
                        f"({list(self.output_devices)})"
                    )

        # The session's num_samples equals number of channels x num_z_planes
        session_cfg = getattr(self.config_manager, "session_config", None)
        if session_cfg is not None:
            num_samples = (session_cfg.session_parameters or {}).get("num_samples")
            if num_samples != self.total_frames:
                raise ValueError(
                    f"{self.name}: session num_samples={num_samples} but "
                    f"{len(self.channels)} channels x {self.frames_per_channel} frames "
                    f"= {self.total_frames}. Set num_samples: {self.total_frames}"
                )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _channel_updates(self, index: int) -> Dict[str, Dict[str, Any]]:
        return copy.deepcopy(self.channels[index].get("output_updates") or {})

    def initialize_model(self):
        """Send the hyperstack layout to the camera's data interface and apply channel 0."""
        di = self.input_devices[self.input_device_name].data_interface
        di.set_hyperstack_layout(
            channel_names=[ch["name"] for ch in self.channels],
            channel_colors=[ch.get("color") for ch in self.channels],
            z_planes=self.frames_per_channel,
            z_step_um=self.z_step_um,
        )

        # Apply channel 0 before the first update_input() acquires a frame
        self._apply_channel(0)
        logger.info(
            f"{self.name}: {len(self.channels)} channels x {self.frames_per_channel} frames, "
            f"starting with '{self.channels[0]['name']}'"
        )

    def _apply_channel(self, index: int):
        """Apply a channel's output_updates by calling each output device's
        update_output() directly, rather than returning them from _check_logic()
        for IOManager.update_output(). Used for channel 0 in initialize_model(),
        since _check_logic() only runs after a frame has been acquired.
        """
        updates = self._channel_updates(index)
        for dev_name, kwargs in updates.items():
            self.output_devices[dev_name].update_output(**kwargs)
        # Record it like BaseClosedLoopLogic.check_logic() records _check_logic() results
        self.event_log.record(updates)

    def process_sample(self, sample: Any):
        """Count the frame just acquired."""
        self.frame_count += 1

    def _check_logic(self) -> Optional[Dict[str, Any]]:
        """After the last frame of each channel, return the next channel's
        output_updates; otherwise None."""
        if self.frame_count % self.frames_per_channel != 0:
            return None
        next_index = self.frame_count // self.frames_per_channel
        if next_index >= len(self.channels):
            return None
        logger.info(
            f"{self.name}: frame {self.frame_count}/{self.total_frames}, "
            f"switching to channel '{self.channels[next_index]['name']}'"
        )
        return self._channel_updates(next_index)

    def get_metadata(self) -> Dict[str, Any]:
        md = super().get_metadata()
        md.update(
            {
                "frames_per_channel": self.frames_per_channel,
                "z_step_um": self.z_step_um,
                "frames_acquired": self.frame_count,
                "channel_schedule": [
                    {
                        "name": ch["name"],
                        "color": ch.get("color"),
                        "start_frame": i * self.frames_per_channel,
                        "end_frame": (i + 1) * self.frames_per_channel - 1,
                        "output_updates": ch.get("output_updates") or {},
                    }
                    for i, ch in enumerate(self.channels)
                ],
            }
        )
        return md
