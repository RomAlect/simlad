"""Unit tests for the Laser model."""

import pytest

import simlad as sld
from simlad.constants import ELEMENTARY_CHARGE, SPEED_OF_LIGHT
from simlad.exceptions import InvalidParameterError


def test_laser_default_initialization() -> None:
    """Verify default parameters and derived physical quantities."""
    laser = sld.Laser()

    assert laser.threshold_current == 10.0
    assert laser.transparency_current == 9.0
    assert laser.confinement_factor == 0.12
    assert laser.central_wavelength == 1550.0

    expected_nth = 1.0 * 10.0e-12 / ELEMENTARY_CHARGE
    expected_n0 = 1.0 * 9.0e-12 / ELEMENTARY_CHARGE
    assert laser.threshold_carrier_number == pytest.approx(expected_nth)
    assert laser.transparency_carrier_number == pytest.approx(expected_n0)
    assert laser.central_frequency == pytest.approx(SPEED_OF_LIGHT / 1550.0)


def test_laser_property_mutation() -> None:
    """Verify setting new valid values updates attributes and derived properties."""
    laser = sld.Laser(threshold_current=12.0, henry_factor=4.5)
    assert laser.threshold_current == 12.0
    assert laser.henry_factor == 4.5

    # Mutate primary attributes
    laser.confinement_factor = 0.25
    laser.threshold_current = 15.0
    laser.transparency_current = 8.0
    laser.initial_phase = -1.57
    laser.gain_compression_factor = 0.0

    assert laser.confinement_factor == 0.25
    assert laser.threshold_current == 15.0
    assert laser.transparency_current == 8.0
    assert laser.initial_phase == -1.57
    assert laser.gain_compression_factor == 0.0

    # Check dynamic recalculation of derived property
    expected_nth = laser.carrier_lifetime * 15.0e-12 / ELEMENTARY_CHARGE
    assert laser.threshold_carrier_number == pytest.approx(expected_nth)


def test_laser_read_only_properties() -> None:
    """Ensure derived properties cannot be overwritten."""
    laser = sld.Laser()

    with pytest.raises(AttributeError):
        laser.threshold_carrier_number = 1.0e8  # type: ignore[misc]

    with pytest.raises(AttributeError):
        laser.transparency_carrier_number = 5.0e7  # type: ignore[misc]

    with pytest.raises(AttributeError):
        laser.central_frequency = 193414.0  # type: ignore[misc]


def test_laser_invalid_parameters_raise_error() -> None:
    """Verify InvalidParameterError is raised on out-of-bounds or wrong-type inputs."""
    # threshold_current <= transparency_current on init
    with pytest.raises(InvalidParameterError):
        sld.Laser(threshold_current=9.0, transparency_current=10.0)

    with pytest.raises(InvalidParameterError):
        sld.Laser(threshold_current=9.0, transparency_current=9.0)

    # threshold_current <= transparency_current on mutation
    laser = sld.Laser(threshold_current=12.0, transparency_current=9.0)
    with pytest.raises(InvalidParameterError):
        laser.threshold_current = 8.0
    with pytest.raises(InvalidParameterError):
        laser.transparency_current = 12.5

    # Out-of-bounds values
    with pytest.raises(InvalidParameterError):
        laser.confinement_factor = 0.0  # must be strictly > 0
    with pytest.raises(InvalidParameterError):
        laser.confinement_factor = 1.2  # must be <= 1.0
    with pytest.raises(InvalidParameterError):
        laser.photon_lifetime = -0.001
    with pytest.raises(InvalidParameterError):
        laser.spontaneous_emission_factor = -1e-5
    with pytest.raises(InvalidParameterError):
        laser.extraction_efficiency = 1.5

    # Wrong types (bool, str)
    with pytest.raises(InvalidParameterError):
        laser.henry_factor = True  # type: ignore[assignment]
    with pytest.raises(InvalidParameterError):
        laser.central_wavelength = "1550"  # type: ignore[assignment]


def test_laser_summary_and_equality() -> None:
    """Verify summary table output, dictionary export, and equality checks."""
    laser1 = sld.Laser(threshold_current=14.0)
    laser2 = sld.Laser(threshold_current=14.0)
    laser3 = sld.Laser(threshold_current=15.0)

    assert laser1 == laser2
    assert laser1 != laser3
    assert len(laser1.to_dict()) == 21

    table = laser1.summary()
    assert "threshold_current" in table
    assert "14" in table
    assert "threshold_carrier_number (derived)" in table
