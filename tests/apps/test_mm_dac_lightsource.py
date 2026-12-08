"""Tests for MMDACLightSourceOutput."""

from unittest.mock import MagicMock

from apps.io.output_device.mm_dac_lightsource import MMDACLightSourceOutput


def test_zeroes_on_configure_clamps_to_max_volts_and_zeroes_on_close():
    dev = MMDACLightSourceOutput("laser", {"dac_device": "DAC488"})
    dev.mmc = MagicMock()

    dev.configure()
    dev.mmc.setProperty.assert_called_with("DAC488", "Volts", 0)

    dev.update_output(intensity=9)
    dev.mmc.setProperty.assert_called_with("DAC488", "Volts", 3.5)

    dev.close()
    dev.mmc.setProperty.assert_called_with("DAC488", "Volts", 0)
