"""Tests for public wavelength constants."""

from prysm import wavelengths


def test_laser_wavelength_constants_are_microns():
    assert wavelengths.HeNe == 0.6328
    assert wavelengths.NdYAG == 1.064
    assert wavelengths.CO2 == 10.6
