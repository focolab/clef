"""
Multichannel z-stack data interface for CLEF.

Buffers uint16 frames acquired channel-by-channel (all z-planes of channel 0,
then all z-planes of channel 1, ...) and saves them as a single ImageJ
hyperstack TIFF with per-channel pseudocolor LUTs, channel labels, display
ranges and z spacing, so it opens in Fiji as a ready-to-view composite.

The hyperstack layout (channel names/colors, planes per channel, z step) is
supplied at runtime via ``set_hyperstack_layout()``, normally by the logic
algorithm that sequences the channels (see ``channel_sequence_logic``), so the
channel table lives in one place.

If no layout was set, or the number of stored frames doesn't match
channels x z-planes, the raw (N, Y, X) stack is saved instead so data is
never lost.

data_interface_parameters:
    display_range_percentiles: [low, high] percentiles used to set each
        channel's initial display range in Fiji (default [0.1, 99.9]).
"""

import logging
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Union

import numpy as np

from core.io.input_device.BaseDataInterface import BaseDataInterface

logger = logging.getLogger(__name__)

# Named pseudocolors -> RGB weights for a linear LUT
NAMED_COLORS = {
    "red": (1, 0, 0),
    "green": (0, 1, 0),
    "blue": (0, 0, 1),
    "white": (1, 1, 1),
    "gray": (1, 1, 1),
    "grey": (1, 1, 1),
    "cyan": (0, 1, 1),
    "magenta": (1, 0, 1),
    "yellow": (1, 1, 0),
}

ColorSpec = Union[str, Sequence[float]]


def make_lut(color: ColorSpec) -> np.ndarray:
    """Return a linear (3, 256) uint8 ImageJ LUT for a named color or RGB triple in [0, 1]."""
    if isinstance(color, str):
        key = color.strip().lower()
        if key not in NAMED_COLORS:
            raise ValueError(f"Unknown color '{color}'. Use one of {sorted(NAMED_COLORS)} or [r, g, b].")
        rgb = NAMED_COLORS[key]
    else:
        rgb = tuple(float(c) for c in color)
        if len(rgb) != 3:
            raise ValueError(f"RGB color must have 3 components, got {color}")
    ramp = np.arange(256, dtype=np.float64)
    return np.clip(np.outer(rgb, ramp), 0, 255).astype(np.uint8)


class MultichannelZStackDataInterface(BaseDataInterface):
    """Stores channel-major uint16 z-stacks and saves an ImageJ composite hyperstack."""

    data_interface_class: ClassVar[Optional[str]] = "multichannel_zstack_data_interface"

    def __init__(self, input_device: Any = None, config: Dict[str, Any] | None = None):
        super().__init__(input_device, config)
        self._samples: Optional[np.ndarray] = None
        self._sample_index = 0

        # Hyperstack layout (set via set_hyperstack_layout)
        self.channel_names: List[str] = []
        self.channel_colors: List[ColorSpec] = []
        self.z_planes: Optional[int] = None
        self.z_step_um: Optional[float] = None

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def set_hyperstack_layout(
        self,
        channel_names: Sequence[str],
        z_planes: int,
        channel_colors: Optional[Sequence[Optional[ColorSpec]]] = None,
        z_step_um: Optional[float] = None,
    ):
        """Describe how stored frames map onto channels and z-planes.

        Frames are assumed channel-major: frame i belongs to channel
        ``i // z_planes`` and plane ``i % z_planes``.
        """
        names = [str(n) for n in channel_names]
        colors = list(channel_colors) if channel_colors is not None else [None] * len(names)
        if len(colors) != len(names):
            raise ValueError("channel_colors must match channel_names in length")
        colors = [c if c is not None else "gray" for c in colors]
        for c in colors:
            make_lut(c)  # validate early, before acquisition starts

        self.channel_names = names
        self.channel_colors = colors
        self.z_planes = int(z_planes)
        self.z_step_um = float(z_step_um) if z_step_um else None
        logger.info(
            f"Hyperstack layout: {len(names)} channels x {self.z_planes} z-planes, "
            f"channels={names}, colors={colors}, z_step={self.z_step_um} um"
        )

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def get_sample_shape(self) -> tuple:
        if self.input_device is not None:
            return (self.input_device.height, self.input_device.width)
        return ()

    def get_sample_dtype(self) -> np.dtype:
        return np.dtype(np.uint16)

    def configure_sampling(self, num_samples: int = 1, **kwargs):
        """Preallocate a (num_samples, height, width) uint16 buffer."""
        shape = (int(num_samples),) + tuple(self.get_sample_shape())
        self._samples = np.zeros(shape, dtype=self.get_sample_dtype())
        self._sample_index = 0
        logger.info(f"Preallocated multichannel sample buffer: shape={shape}")

    def store_input(self, sample: Any):
        self.input_store = sample
        if sample is None:
            return
        if self._samples is not None and self._sample_index < self._samples.shape[0]:
            self._samples[self._sample_index] = sample
        self._sample_index += 1

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def _display_ranges(self, stack_czyx: np.ndarray) -> List[float]:
        lo_pct, hi_pct = self.config.get("display_range_percentiles", [0.1, 99.9])
        ranges: List[float] = []
        for c in range(stack_czyx.shape[0]):
            # Subsample in XY so this stays fast on full-frame sCMOS stacks
            sub = stack_czyx[c, :, ::4, ::4]
            lo, hi = np.percentile(sub, [lo_pct, hi_pct])
            if hi <= lo:
                hi = lo + 1
            ranges.extend([float(lo), float(hi)])
        return ranges

    def save_data(self, **kwargs):
        """Save as an ImageJ ZCYX composite hyperstack (or raw stack as a fallback)."""
        filepath = kwargs.get("filepath")
        if filepath is None:
            logger.warning("No filepath provided to save_data, skipping")
            return
        if self._samples is None:
            logger.warning("No sample buffer configured, nothing to save")
            return

        try:
            import tifffile as tf
        except ImportError:
            logger.error("tifffile not installed, cannot save TIFF data")
            return

        filepath = str(filepath)
        if not filepath.endswith(".tiff"):
            filepath += ".tiff"

        n = min(self._sample_index, self._samples.shape[0])
        data = self._samples[:n]

        n_ch = len(self.channel_names)
        if not n_ch or not self.z_planes or n != n_ch * self.z_planes:
            logger.warning(
                f"Stored {n} frames but layout is {n_ch} channels x {self.z_planes} planes; "
                f"saving raw (N, Y, X) stack instead of a hyperstack"
            )
            tf.imwrite(filepath, data)
            logger.info(f"Saved {n} raw frames to {filepath} (shape={data.shape})")
            return

        height, width = data.shape[1:]
        czyx = data.reshape(n_ch, self.z_planes, height, width)
        # ImageJ hyperstacks are stored TZCYX (channel varies fastest)
        zcyx = np.ascontiguousarray(czyx.transpose(1, 0, 2, 3))

        metadata: Dict[str, Any] = {
            "axes": "ZCYX",
            "mode": "composite",
            "unit": "um",
            "LUTs": [make_lut(c) for c in self.channel_colors],
            "Ranges": tuple(self._display_ranges(czyx)),
            "Labels": [name for _ in range(self.z_planes) for name in self.channel_names],
        }
        if self.z_step_um:
            metadata["spacing"] = self.z_step_um

        tf.imwrite(filepath, zcyx, imagej=True, metadata=metadata)
        logger.info(
            f"Saved hyperstack to {filepath}: shape(ZCYX)={zcyx.shape}, "
            f"channels={self.channel_names}"
        )

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "data_interface_class": self.data_interface_class,
            "sample_shape": self.get_sample_shape(),
            "sample_dtype": str(self.get_sample_dtype()),
            "samples_stored": self._sample_index,
            "buffer_size": self._samples.shape[0] if self._samples is not None else 0,
            "axes_saved": "ZCYX",
            "channel_names": self.channel_names,
            "channel_colors": [c if isinstance(c, str) else list(c) for c in self.channel_colors],
            "z_planes": self.z_planes,
            "z_step_um": self.z_step_um,
        }
