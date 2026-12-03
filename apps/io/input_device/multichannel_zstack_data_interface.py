"""
Multichannel z-stack data interface for CLEF.

Buffers uint16 frames acquired channel-by-channel (all z-planes of channel 0,
then all z-planes of channel 1, ...) and saves them as a single ImageJ
hyperstack TIFF with per-channel pseudocolor LUTs, channel labels, display
ranges and z spacing.

The hyperstack layout (channel names/colors, planes per channel, z step) is
supplied at runtime via ``set_hyperstack_layout()``, by ``channel_sequence_logic``.

If no layout was set, or the number of stored frames doesn't match
channels x z-planes, the raw (N, Y, X) stack is saved.
"""

import logging
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Union

import numpy as np

from apps.io.input_device.uint16_data_interface import Uint16DataInterface

logger = logging.getLogger(__name__)

# Named pseudocolors -> RGB weights for a linear LUT
NAMED_COLORS = {
    "red": (1, 0, 0),
    "green": (0, 1, 0),
    "blue": (0, 0, 1),
    "white": (1, 1, 1),
}

ColorSpec = Union[str, Sequence[float]]

# Percentiles of each channel's stack used as its initial display range
DISPLAY_RANGE_PERCENTILES = (0.1, 99.9)


def make_lut(color: ColorSpec) -> np.ndarray:
    """Return a linear (3, 256) uint8 ImageJ LUT for a named color or RGB triple in [0, 1]."""
    if isinstance(color, str):
        key = color.strip().lower()
        if key not in NAMED_COLORS:
            raise ValueError(
                f"Unknown color '{color}'. Use one of {sorted(NAMED_COLORS)} or [r, g, b]."
            )
        rgb = NAMED_COLORS[key]
    else:
        rgb = tuple(float(c) for c in color)
        if len(rgb) != 3:
            raise ValueError(f"RGB color must have 3 components, got {color}")
    ramp = np.arange(256, dtype=np.float64)
    return np.clip(np.outer(rgb, ramp), 0, 255).astype(np.uint8)


class MultichannelZStackDataInterface(Uint16DataInterface):
    """Uint16DataInterface that saves its channel-major frames as an ImageJ composite hyperstack.

    Buffering (configure_sampling / store_input) is inherited unchanged.
    """

    data_interface_class: ClassVar[Optional[str]] = "multichannel_zstack_data_interface"

    def __init__(self, input_device: Any = None, config: Dict[str, Any] | None = None):
        super().__init__(input_device, config)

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
        channel_colors: Sequence[Optional[ColorSpec]],
        z_planes: int,
        z_step_um: float,
    ):
        """Describe how stored frames map onto channels and z-planes.

        Frames are channel-major: frame i belongs to channel ``i // z_planes``
        and plane ``i % z_planes``. A channel color of None is shown white (grayscale).
        """
        if len(channel_colors) != len(channel_names):
            raise ValueError("channel_colors must match channel_names in length")
        names = [str(n) for n in channel_names]
        colors = [c if c is not None else "white" for c in channel_colors]
        for c in colors:
            make_lut(c)  # validate early, before acquisition starts

        self.channel_names = names
        self.channel_colors = colors
        self.z_planes = int(z_planes)
        self.z_step_um = float(z_step_um)
        logger.info(
            f"Hyperstack layout: {len(names)} channels x {self.z_planes} z-planes, "
            f"channels={names}, colors={colors}, z_step={self.z_step_um} um"
        )

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def _display_ranges(self, stack_czyx: np.ndarray) -> List[float]:
        """Return each channel's display range, flattened as ImageJ's Ranges
        expects: [min0, max0, min1, max1, ...]."""
        ranges: List[float] = []
        for c in range(stack_czyx.shape[0]):
            # Compute percentiles on every 4th pixel in x and y
            sub = stack_czyx[c, :, ::4, ::4]
            lo, hi = np.percentile(sub, DISPLAY_RANGE_PERCENTILES)
            # A flat channel (e.g. all dark) gives lo == hi; max must be > min
            if hi <= lo:
                hi = lo + 1
            ranges.extend([float(lo), float(hi)])
        return ranges

    def save_data(self, **kwargs):
        """Save as an ImageJ ZCYX composite hyperstack. If no layout was set or the
        stored frames don't fill it, save the raw (N, Y, X) stack via
        Uint16DataInterface.save_data() instead, so no data is lost."""
        n = (
            min(self._sample_index, self._samples.shape[0])
            if self._samples is not None
            else 0
        )
        n_ch = len(self.channel_names)
        if not n_ch or n != n_ch * self.z_planes:
            logger.warning(
                f"Stored {n} frames but layout is {n_ch} channels x {self.z_planes} planes; "
                f"saving raw (N, Y, X) stack instead of a hyperstack"
            )
            super().save_data(**kwargs)
            return

        filepath = kwargs.get("filepath")
        if filepath is None:
            logger.warning("No filepath provided to save_data, skipping")
            return

        try:
            import tifffile as tf
        except ImportError:
            logger.error("tifffile not installed, cannot save TIFF data")
            return

        filepath = str(filepath)
        if not filepath.endswith(".tiff"):
            filepath += ".tiff"

        data = self._samples[:n]
        height, width = data.shape[1:]
        czyx = data.reshape(n_ch, self.z_planes, height, width)
        # Hyperstacks are stored TZCYX (channel varies fastest)
        zcyx = np.ascontiguousarray(czyx.transpose(1, 0, 2, 3))

        metadata: Dict[str, Any] = {
            "axes": "ZCYX",
            "mode": "composite",
            "unit": "um",
            "LUTs": [make_lut(c) for c in self.channel_colors],
            "Ranges": tuple(self._display_ranges(czyx)),
            "Labels": [
                name for _ in range(self.z_planes) for name in self.channel_names
            ],
            "spacing": self.z_step_um,
        }

        tf.imwrite(filepath, zcyx, imagej=True, metadata=metadata)
        logger.info(
            f"Saved hyperstack to {filepath}: shape(ZCYX)={zcyx.shape}, "
            f"channels={self.channel_names}"
        )

    def get_metadata(self) -> Dict[str, Any]:
        md = super().get_metadata()
        md.update(
            {
                "axes_saved": "ZCYX",
                "channel_names": self.channel_names,
                "channel_colors": [
                    c if isinstance(c, str) else list(c) for c in self.channel_colors
                ],
                "z_planes": self.z_planes,
                "z_step_um": self.z_step_um,
            }
        )
        return md
