"""Unit tests for RegularPumpSignal and RandomPumpSignal generators."""

import numpy as np
import pytest

import simlad as sld
from simlad.exceptions import InvalidParameterError


def test_regular_pump_levels_and_periodicity() -> None:
    """Verify bias/peak levels, pulse width, and periodicity without filtering."""
    pump = sld.regular_pump_signal(
        period=2.0,
        pulse_width=0.8,
        pulse_rise_fall_time=0.005,
        t_max=4.0,
        dt=0.001,
        bias_current=5.0,
        peak_to_peak_current=15.0,
    )

    assert isinstance(pump, sld.PumpSignal)
    assert pump.dt == pytest.approx(0.001)
    assert pump.t_max == pytest.approx(4.0)

    # Just before pulse ends (t = 0.79 ns), current should reach bias + peak_to_peak = 20 mA
    assert pump.at(0.79) == pytest.approx(20.0, rel=1e-3)
    # In the off-state between pulses (t = 1.5 ns), current should decay back to bias = 5 mA
    assert pump.at(1.5) == pytest.approx(5.0, abs=1e-3)
    # Second period should repeat the first period (t = 2.79 ns -> ~20 mA)
    assert pump.at(2.79) == pytest.approx(20.0, rel=1e-3)


def test_regular_pump_time_shift_and_filtering() -> None:
    """Verify time_shift delays pulse onset and lowpass filters smooth edges."""
    shifted = sld.regular_pump_signal(
        period=1.0,
        pulse_width=0.5,
        time_shift=0.5,
        t_max=1.0,
        dt=0.002,
        bias_current=2.0,
        peak_to_peak_current=10.0,
    )
    # Before time_shift = 0.5 ns, signal stays at bias_current
    assert shifted.at(0.3) == pytest.approx(2.0)
    assert shifted.at(0.9) == pytest.approx(12.0, rel=1e-2)

    for fname in ("bessel", "butterworth", "chebyshev1", "chebyshev2"):
        filtered = sld.regular_pump_signal(
            period=1.0,
            pulse_width=0.5,
            t_max=2.0,
            dt=0.002,
            filter_name=fname,
            filter_order=2,
            cutoff_frequency=2.0,
        )
        assert filtered.current.shape == (1000,)
        assert np.all(np.isfinite(filtered.current))


def test_random_pump_bit_string_and_seed() -> None:
    """Verify deterministic bit-string generation and reproducible RNG seeds."""
    pump_bits = sld.random_pump_signal(
        period=1.0,
        pulse_width=0.6,
        pulse_rise_fall_time=0.005,
        t_max=3.0,
        dt=0.002,
        bias_current=4.0,
        peak_to_peak_current=16.0,
        random_bit_string="101",
    )

    # Bit 0 is '1' -> high at t = 0.5 ns
    assert pump_bits.at(0.5) == pytest.approx(20.0, rel=1e-3)
    # Bit 1 is '0' -> stays at bias at t = 1.5 ns
    assert pump_bits.at(1.5) == pytest.approx(4.0, abs=1e-3)
    # Bit 2 is '1' -> high at t = 2.5 ns
    assert pump_bits.at(2.5) == pytest.approx(20.0, rel=1e-3)

    # Same seed must produce identical waveforms
    p1 = sld.random_pump_signal(t_max=5.0, dt=0.005, seed=42)
    p2 = sld.random_pump_signal(t_max=5.0, dt=0.005, seed=42)
    np.testing.assert_allclose(p1.current, p2.current)


def test_pump_validation_errors() -> None:
    """Verify invalid pump parameters raise InvalidParameterError."""
    with pytest.raises(InvalidParameterError):
        sld.regular_pump_signal(period=1.0, pulse_width=1.2)
    with pytest.raises(InvalidParameterError):
        sld.regular_pump_signal(filter_name="unknown_filter")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        sld.regular_pump_signal(dt=0.01, filter_name="bessel", cutoff_frequency=60.0)  # >= Nyquist (50 GHz)
    with pytest.raises(InvalidParameterError):
        sld.random_pump_signal(random_bit_string="10201")
