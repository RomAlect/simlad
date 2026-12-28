"""Unit tests for Signal, PumpSignal, and LaserSignal classes."""

import numpy as np
import pytest

import simlad as sld
from simlad.constants import SPEED_OF_LIGHT
from simlad.exceptions import InvalidParameterError


def test_pump_signal_properties_and_mutation() -> None:
    """Verify PumpSignal grid properties, interpolation, and current mutation."""
    t = np.arange(0.0, 2.0, 0.01)  # 200 points, dt = 0.01 ns, t_max = 2.0 ns
    current = 10.0 + 5.0 * np.sin(2.0 * np.pi * t)
    pump = sld.PumpSignal(time_grid=t, current=current)

    assert len(pump) == 200
    assert pump.dt == pytest.approx(0.01)
    assert pump.t_min == pytest.approx(0.0)
    assert pump.t_max == pytest.approx(2.0)
    np.testing.assert_allclose(pump.current, current)

    # Scalar and array interpolation via .at()
    assert pump.at(0.25) == pytest.approx(15.0, rel=1e-3)
    interp_vals = pump.at(np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(interp_vals, [10.0, 10.0, 10.0], atol=1e-12)

    # Mutate current array directly
    new_current = np.full_like(t, 12.5)
    pump.current = new_current
    np.testing.assert_allclose(pump.current, 12.5)

    # Invalid current mutation raises InvalidParameterError
    with pytest.raises(InvalidParameterError):
        pump.current = np.ones(10)  # wrong shape
    with pytest.raises(InvalidParameterError):
        bad = new_current.copy()
        bad[5] = np.nan
        pump.current = bad


def test_pump_signal_addition_same_and_different_grids() -> None:
    """Verify addition (+) of two PumpSignal instances on identical and mismatched grids."""
    t1 = np.arange(0.0, 1.0, 0.01)  # 100 points, t_max = 1.0 ns
    p1 = sld.PumpSignal(t1, np.full_like(t1, 5.0))
    p2 = sld.PumpSignal(t1, np.full_like(t1, 15.0))

    # Identical grids
    p_sum = p1 + p2
    assert isinstance(p_sum, sld.PumpSignal)
    assert len(p_sum) == 100
    np.testing.assert_allclose(p_sum.current, 20.0)

    # Different grids (dt=0.01 vs dt=0.005, different end times)
    t_fine = np.arange(0.0, 2.0, 0.005)  # 400 points, t_max = 2.0 ns
    p_fine = sld.PumpSignal(t_fine, np.full_like(t_fine, 10.0))

    p_combined = p1 + p_fine
    assert p_combined.dt == pytest.approx(0.005)
    assert p_combined.t_max == pytest.approx(2.0)
    # p1 clamps to its last value (5.0 mA) beyond 1.0 ns, plus 10.0 mA = 15.0 mA
    np.testing.assert_allclose(p_combined.current, 15.0)


def test_laser_signal_physical_properties() -> None:
    """Verify power, wrapped/unwrapped phase, central frequency, and field mutation."""
    t = np.linspace(0.0, 1.0, 1001)
    power_expected = 4.0  # mW
    # Linear phase ramp exceeding 2*pi to test phase unwrapping
    phase_expected = 10.0 * t
    field = np.sqrt(power_expected) * np.exp(-1j * phase_expected)

    sig = sld.LaserSignal(time_grid=t, complex_field=field, central_wavelength=1550.0)

    assert sig.central_wavelength == 1550.0
    assert sig.central_frequency == pytest.approx(SPEED_OF_LIGHT / 1550.0)
    np.testing.assert_allclose(sig.power, power_expected)
    np.testing.assert_allclose(sig.unwrapped_phase, phase_expected, atol=1e-12)
    # Wrapped phase must stay within [-pi, pi]
    assert np.all(sig.phase >= -np.pi) and np.all(sig.phase <= np.pi)

    # Mutate wavelength and complex field
    sig.central_wavelength = 1310.0
    assert sig.central_wavelength == 1310.0
    assert sig.central_frequency == pytest.approx(SPEED_OF_LIGHT / 1310.0)

    sig.complex_field = np.zeros_like(field)
    np.testing.assert_allclose(sig.power, 0.0)


def test_laser_signal_scaling_and_phase_shift() -> None:
    """Verify multiplication (*) scales amplitude and shifts optical phase."""
    t = np.linspace(0.0, 1.0, 101)
    field = np.full(101, 2.0 + 0.0j)  # P = 4 mW, phi = 0
    sig = sld.LaserSignal(t, field, central_wavelength=1550.0)

    # Attenuate field amplitude by 0.5 (power drops by 4x to 1 mW) and shift phase by pi/3
    shift = np.pi / 3.0
    mod_sig = 0.5 * sig * np.exp(-1j * shift)

    assert isinstance(mod_sig, sld.LaserSignal)
    assert mod_sig.central_wavelength == 1550.0
    np.testing.assert_allclose(mod_sig.power, 1.0)
    np.testing.assert_allclose(mod_sig.phase, shift)


def test_signal_cut_method() -> None:
    """Verify .cut() slices both PumpSignal and LaserSignal and resets t_min to 0."""
    t = np.arange(0.0, 5.0, 0.01)  # 500 points, dt = 0.01 ns, t_max = 5.0 ns
    pump = sld.PumpSignal(t, t * 10.0)
    laser_sig = sld.LaserSignal(t, np.sqrt(t + 1.0) * np.exp(-1j * 0.0), central_wavelength=1550.0)

    cut_pump = pump.cut(t_min=1.0, t_max=3.0)
    assert len(cut_pump) == 200
    assert cut_pump.t_min == pytest.approx(0.0)
    assert cut_pump.t_max == pytest.approx(2.0)
    assert cut_pump.current[0] == pytest.approx(10.0)
    assert cut_pump.current[-1] == pytest.approx(29.9)

    cut_laser = laser_sig.cut(t_min=2.0)
    assert len(cut_laser) == 300
    assert cut_laser.t_min == pytest.approx(0.0)
    assert cut_laser.t_max == pytest.approx(3.0)
    assert cut_laser.power[0] == pytest.approx(3.0)
    assert cut_laser.power[-1] == pytest.approx(5.99)



def test_signal_validation_errors() -> None:
    """Verify invalid grids, mismatched shapes, or non-finite values raise InvalidParameterError."""
    # Non-monotonic time grid
    with pytest.raises(InvalidParameterError):
        sld.PumpSignal(np.array([0.0, 1.0, 0.5]), np.array([1.0, 2.0, 3.0]))

    # Fewer than 2 time points
    with pytest.raises(InvalidParameterError):
        sld.PumpSignal(np.array([0.0]), np.array([1.0]))

    # Shape mismatch
    with pytest.raises(InvalidParameterError):
        sld.LaserSignal(np.array([0.0, 1.0, 2.0]), np.array([1.0 + 0j, 2.0 + 0j]))

    # Non-finite values (NaN / Inf)
    with pytest.raises(InvalidParameterError):
        sld.PumpSignal(np.array([0.0, 1.0, np.inf]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(InvalidParameterError):
        sld.LaserSignal(np.array([0.0, 1.0]), np.array([1.0 + 0j, np.nan + 0j]))

    # Invalid central wavelength
    with pytest.raises(InvalidParameterError):
        sld.LaserSignal(np.array([0.0, 1.0]), np.array([1.0 + 0j, 1.0 + 0j]), central_wavelength=-1550.0)

    # Invalid cut bounds
    sig = sld.PumpSignal(np.linspace(0.0, 2.0, 21), np.ones(21))
    with pytest.raises(InvalidParameterError):
        sig.cut(t_min=-0.5, t_max=1.0)
    with pytest.raises(InvalidParameterError):
        sig.cut(t_min=1.5, t_max=1.0)
    with pytest.raises(InvalidParameterError):
        sig.cut(t_min=0.0, t_max=5.0)
