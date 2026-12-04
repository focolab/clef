"""
Micro-Manager Stage Output Device for CLEF.

Uploads a z-position buffer to an ASI stage at configure-time.
The stage free-runs via TTL triggering during acquisition;
update_output() is a no-op for this demo.

Instantiates its own pycromanager Core object.
"""

import logging
from typing import Any, ClassVar, Dict, Optional

from core.io.output_device.BaseOutputDevice import BaseOutputDevice

logger = logging.getLogger(__name__)

# How far from 0 the z stage may read at the start of a run, in um
Z_ZERO_TOLERANCE_UM = 0.1


class MicroManagerStageOutput(BaseOutputDevice):
    """Output device that configures a Micro-Manager z-stage with a position buffer."""

    device_class: ClassVar[Optional[str]] = "micromanager_stage"
    device_type: ClassVar[Optional[str]] = "hardware"

    def __init__(self, name: str, config: Dict[str, Any] | None = None, io_manager: Any = None):
        super().__init__(name, config, io_manager=io_manager)
        self.mmc = None
        self._stage_device = None

    def connect(self):
        """Instantiate pycromanager Core connection and check the stage is at z=0."""
        from pycromanager import Core
        self.mmc = Core(convert_camel_case=False)
        logger.info(f"MicroManagerStageOutput '{self.name}' connected to pycromanager Core")
        self._check_at_zero()

    def _check_at_zero(self):
        """Raise if the z stage is not at 0, since every run starts from z=0.

        Runs in connect(), before save_state(), so a refused run leaves the
        stage where it is.
        """
        stage_device = self.mmc.getFocusDevice()
        z = self.mmc.getPosition(stage_device)
        if abs(z) > Z_ZERO_TOLERANCE_UM:
            raise RuntimeError(
                f"{self.name}: {stage_device} is at z={z} um. Set it to 0 in "
                f"Micro-Manager and refocus with the coarse focus before starting a run."
            )

    def _save_state(self) -> Optional[Dict[str, Any]]:
        """Return the TTL State that configure() will change.

        None for a single plane, since configure() then changes nothing.
        """
        if self.config.get("num_z_planes", 1) <= 1:
            return None
        ttl_device = self.config.get("ttl_device")
        return {
            "stage_device": self.mmc.getFocusDevice(),
            "ttl_device": ttl_device,
            "ttl_state": self.mmc.getProperty(ttl_device, "State") if ttl_device else None,
        }

    def _restore_state(self, state: Dict[str, Any]):
        """Stop the stage and TTL sequences, return the stage to z=0, and put
        back the saved TTL State."""
        stage_device = state["stage_device"]
        self.mmc.stopStageSequence(stage_device)
        self.mmc.waitForDevice(stage_device)
        self.mmc.setPosition(stage_device, 0)
        self.mmc.waitForDevice(stage_device)

        ttl_device = state["ttl_device"]
        if ttl_device:
            self.mmc.stopPropertySequence(ttl_device, "State")
            self.mmc.setProperty(ttl_device, "State", state["ttl_state"])

    def configure(self):
        """Upload z-position buffer and TTL property sequences to ASI stage."""
        from pycromanager import JavaObject

        cfg = self.config
        num_z_planes = cfg.get("num_z_planes", 1)
        z_step = cfg.get("z_step_size_um", 1.0)
        ttl_device = cfg.get("ttl_device")
        ttl_state = cfg.get("ttl_state")

        if num_z_planes <= 1:
            logger.info(f"MicroManagerStageOutput '{self.name}': single plane, no buffer upload needed")
            return

        # Ensure z_step is nonzero to avoid stage hang
        if z_step == 0:
            z_step = 1.0
            logger.warning("z_step was 0, setting to 1 to avoid hanging")

        # Compute symmetric z range around 0
        z_start = -(num_z_planes - 1) * z_step / 2
        z_end = (num_z_planes - 1) * z_step / 2

        self._stage_device = self.mmc.getFocusDevice()

        # Build position and TTL vectors
        dv = JavaObject("mmcorej.DoubleVector")
        sv = JavaObject("mmcorej.StrVector")
        z_positions = []

        z = z_start
        while z <= z_end:
            dv.add(z)
            z_positions.append(z)
            sv.add(str(ttl_state))
            z += z_step

        logger.info(f"Uploading {len(z_positions)} z-positions to ASI stage: {z_positions}")

        # Upload and start sequences
        self.mmc.setPosition(self._stage_device, z_start)
        self.mmc.waitForDevice(self._stage_device)
        self.mmc.stopStageSequence(self._stage_device)
        self.mmc.loadStageSequence(self._stage_device, dv)
        self.mmc.stopPropertySequence(ttl_device, "State")
        if ttl_state is not None:
            self.mmc.loadPropertySequence(ttl_device, "State", sv)
            self.mmc.startStageSequence(self._stage_device)
            self.mmc.startPropertySequence(ttl_device, "State")
        else:
            # Structural scans (e.g. NeuroPAL): run the stage sequence only and
            # leave the TTL sequence stopped, so TTL1-8 State stays whatever a
            # config preset (e.g. "Channel") sets it to.
            self.mmc.startStageSequence(self._stage_device)

        logger.info(
            f"MicroManagerStageOutput '{self.name}' configured: "
            f"{len(z_positions)} planes from {z_start} to {z_end} um"
        )

    def _update_output(self, **kwargs):
        """No-op. Stage runs autonomously via TTL triggering."""
        pass

    def close(self):
        """Nothing to close; restore_state() already stopped the sequences and
        moved the stage back."""
        logger.info(f"MicroManagerStageOutput '{self.name}' closed")
