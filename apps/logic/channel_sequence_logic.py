"""
Channel sequence logic for CLEF.

Steps through a table of hardware states ("channels"), holding each for a
fixed number of frames, e.g. a multichannel structural z-scan where every
channel is a full z-stack. Hardware-agnostic: each channel is just a dict of
``{output_device_name: update_output kwargs}``, the same format
``_check_logic`` returns, so any output devices can be sequenced.

Timing within each ClosedLoopEngine.loop() iteration (update_input ->
process_sample -> check_logic -> update_output):
  - channel 0 is applied in initialize_model(), before the first update_input()
  - after the last frame of channel k, _check_logic() returns channel k+1's
    updates, which IOManager.update_output() applies before the next
    update_input() acquires a frame

Configuration is validated at construction, before any hardware is touched:
the session's num_samples must equal len(channels) * frames_per_channel, and
every device named in output_updates must be listed in output_device_names.

logic_parameters:
    channels: list of
        name: str                 channel label (saved in the TIFF / metadata)
        color: str | [r, g, b]    pseudocolor for the saved hyperstack (optional)
        output_updates: {output_device_name: {kwargs}}
    z_stage_output_name: str      the micromanager_stage output device; its
                                  num_z_planes sets frames per channel and its
                                  z_step_size_um the saved z spacing
    input_device_name: str        optional; camera whose data interface receives
                                  the hyperstack layout (default: first input)
"""

import copy
import logging
from typing import Any, ClassVar, Dict, List, Optional, Tuple

from core.logic.BaseClosedLoopLogic import BaseClosedLoopLogic

logger = logging.getLogger(__name__)


class ChannelSequenceLogic(BaseClosedLoopLogic):
    """Sequences output-device states, holding each for N frames."""

    logic_class: ClassVar[Optional[str]] = "channel_sequence_logic"

    def __init__(self, name: str, config: Dict[str, Any] | None = None, *args, **kwargs):
        super().__init__(name, config, *args, **kwargs)

        cfg = self.config
        self.channels: List[Dict[str, Any]] = list(cfg.get("channels") or [])
        self.frames_per_channel, self.z_step_um = self._read_z_stage()
        self.total_frames = self.frames_per_channel * len(self.channels)
        self.input_device_name = cfg.get("input_device_name") or next(iter(self.input_devices), None)

        self.frame_count = 0
        self.current_channel_index = 0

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
        return int(stage_cfg.get("num_z_planes", 1)), float(stage_cfg.get("z_step_size_um", 1.0))

    def _validate(self):
        if not self.channels:
            raise ValueError(f"{self.name}: 'channels' must be a non-empty list")
        if self.frames_per_channel < 1:
            stage_name = self.config.get("z_stage_output_name")
            raise ValueError(f"{self.name}: {stage_name}.num_z_planes must be >= 1")

        seen = set()
        for i, ch in enumerate(self.channels):
            ch_name = ch.get("name")
            if not ch_name:
                raise ValueError(f"{self.name}: channel {i} has no 'name'")
            if ch_name in seen:
                raise ValueError(f"{self.name}: duplicate channel name '{ch_name}'")
            seen.add(ch_name)
            for dev in (ch.get("output_updates") or {}):
                if dev not in self.output_devices:
                    raise ValueError(
                        f"{self.name}: channel '{ch_name}' updates output device '{dev}', "
                        f"which is not in io_parameters.output_device_names "
                        f"({list(self.output_devices)})"
                    )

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
        # Hand the hyperstack layout to the camera's data interface, if it takes one
        if self.input_device_name and self.input_device_name in self.input_devices:
            di = self.input_devices[self.input_device_name].data_interface
            if hasattr(di, "set_hyperstack_layout"):
                di.set_hyperstack_layout(
                    channel_names=[ch["name"] for ch in self.channels],
                    channel_colors=[ch.get("color") for ch in self.channels],
                    z_planes=self.frames_per_channel,
                    z_step_um=self.z_step_um,
                )

        # Apply channel 0 before the first update_input() acquires a frame
        self.current_channel_index = 0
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
        # Same payload shape as check_logic() records; channel_schedule in
        # get_metadata() maps frames -> channel names.
        self.event_log.record(updates)

    def process_sample(self, sample: Any):
        self.frame_count += 1

    def _check_logic(self) -> Optional[Dict[str, Any]]:
        if self.frame_count % self.frames_per_channel != 0:
            return None
        next_index = self.frame_count // self.frames_per_channel
        if next_index >= len(self.channels):
            return None
        self.current_channel_index = next_index
        logger.info(
            f"{self.name}: frame {self.frame_count}/{self.total_frames}, "
            f"switching to channel '{self.channels[next_index]['name']}'"
        )
        return self._channel_updates(next_index)

    def get_metadata(self) -> Dict[str, Any]:
        md = super().get_metadata()
        md.update({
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
        })
        return md
