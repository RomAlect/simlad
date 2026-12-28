"""Unit tests for Beamsplitter, MZI, and OpticalBandpassFilter."""

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless test execution
import matplotlib.pyplot as plt
import numpy as np
import pytest

import simlad as sld
from simlad.constants import SPEED_OF_LIGHT
from simlad.exceptions import InvalidParameterError


def test_beamsplitter_single_input_and_energy_conservation() -> None:
    """Verify power splitting ratio and total power conservation in Beamsplitter."""
    t = np.linspace(0.0, 2.0, 201)
    p1_in = 4.0 * np.exp(-((t - 1.0) / 0.3) ** 2)
    sig1 = sld.LaserSignal(t, np.sqrt(p1_in) + 0.0j, central_wavelength=1550.0)

    bs = sld.Beamsplitter(transmission=0.3, phase_shift=0.5 * np.pi)
    out1, out2 = bs(input1=sig1)

    np.testing.assert_allclose(out1.power, 0.3 * p1_in)
    np.testing.assert_allclose(out2.power, 0.7 * p1_in)
    np.testing.assert_allclose(out1.power + out2.power, p1_in)


def test_beamsplitter_two_beam_interference_and_beating() -> None:
    """Verify constructive/destructive interference and multi-wavelength beat frequency."""
    t = np.linspace(0.0, 2.0, 2001)  # dt = 0.001 ns
    sig1 = sld.LaserSignal(t, np.full(t.shape, 1.0 + 0.0j), central_wavelength=1550.0)
    sig2 = sld.LaserSignal(t, np.full(t.shape, 1.0 + 0.0j), central_wavelength=1550.0)

    # 50/50 BS with phase_shift = 0: out1 = (E1 + E2)/sqrt(2), out2 = (-E1 + E2)/sqrt(2)
    bs_zero = sld.Beamsplitter(transmission=0.5, phase_shift=0.0)
    out1, out2 = bs_zero(sig1, sig2)
    np.testing.assert_allclose(out1.power, 2.0)  # Constructive
    np.testing.assert_allclose(out2.power, 0.0, atol=1e-14)  # Destructive

    # Multi-wavelength beating (detuning = 5 GHz -> beat period = 0.2 ns)
    detuning_ghz = 5.0
    lambda2 = SPEED_OF_LIGHT / (SPEED_OF_LIGHT / 1550.0 + detuning_ghz)
    sig2_detuned = sld.LaserSignal(t, np.full(t.shape, 1.0 + 0.0j), central_wavelength=lambda2)

    out1_beat, out2_beat = bs_zero(sig1, sig2_detuned)
    # Total power is still conserved at every instant: P1 + P2 = 1 + 1 = 2 mW
    np.testing.assert_allclose(out1_beat.power + out2_beat.power, 2.0)
    # Beat envelope oscillates between 0 and 2 mW
    assert np.min(out1_beat.power) == pytest.approx(0.0, abs=1e-4)
    assert np.max(out1_beat.power) == pytest.approx(2.0, rel=1e-4)


def test_mzi_interference_and_time_delay() -> None:
    """Verify MZI phase-controlled interference and time-delayed pulse overlap."""
    t = np.arange(0.0, 2.0, 0.001)  # 2000 points, dt = 0.001 ns, t_max = 2.0 ns
    sig = sld.LaserSignal(t, np.full(t.shape, 2.0 + 0.0j), central_wavelength=1550.0)  # P_in = 4 mW

    # Zero delay, phase_shift = 0 -> all power goes to output2 (cross port)
    mzi0 = sld.MZI(time_delay=0.0, phase_shift=0.0)
    out1, out2 = mzi0(input1=sig)
    np.testing.assert_allclose(out1.power, 0.0, atol=1e-14)
    np.testing.assert_allclose(out2.power, 4.0)

    # Zero delay, phase_shift = pi -> all power switches to output1 (bar port)
    mzi_pi = sld.MZI(time_delay=0.0, phase_shift=np.pi)
    out1_pi, out2_pi = mzi_pi(input1=sig)
    np.testing.assert_allclose(out1_pi.power, 4.0)
    np.testing.assert_allclose(out2_pi.power, 0.0, atol=1e-14)

    # Non-zero delay extends time grid and conserves total pulse energy
    pulse = np.sqrt(4.0 * np.exp(-((t - 1.0) / 0.15) ** 2)) + 0.0j
    pulse_sig = sld.LaserSignal(t, pulse, central_wavelength=1550.0)

    mzi_delay = sld.MZI(time_delay=0.5, phase_shift=0.25 * np.pi)
    d_out1, d_out2 = mzi_delay(input1=pulse_sig)
    assert d_out1.t_max == pytest.approx(2.5)

    energy_in = np.trapezoid(pulse_sig.power, pulse_sig.time_grid)
    energy_out = np.trapezoid(d_out1.power + d_out2.power, d_out1.time_grid)
    assert energy_out == pytest.approx(energy_in, rel=1e-3)


def test_optical_bandpass_filter_transmission_reflection_and_plot() -> None:
    """Verify bandpass filtering of two-tone signal, energy conservation, and plotting."""
    t = np.arange(0.0, 4.0, 0.001)  # dt = 0.001 ns -> Fs = 1000 GHz, df = 0.25 GHz
    # Two-tone optical field: tone A at 0 GHz offset (1 mW), tone B at +50 GHz offset (1 mW)
    field = 1.0 * np.exp(-1j * 0.0 * t) + 1.0 * np.exp(-1j * 2.0 * np.pi * 50.0 * t)
    sig = sld.LaserSignal(t, field, central_wavelength=1550.0)

    # Filter centered at 0 GHz with 20 GHz bandwidth passes tone A and rejects tone B
    obpf = sld.OpticalBandpassFilter(
        frequency_bandwidth=20.0,
        relative_central_frequency=0.0,
        phase_response=True,
    )
    trans_sig, refl_sig = obpf(sig)

    # Tone A (1 mW) passes through transmission port; Tone B (1 mW) exits reflection port
    assert np.mean(trans_sig.power[500:-500]) == pytest.approx(1.0, rel=1e-2)
    assert np.mean(refl_sig.power[500:-500]) == pytest.approx(1.0, rel=1e-2)

    # Total power conservation across transmission and reflection ports
    total_power_in = np.mean(sig.power)
    total_power_out = np.mean(trans_sig.power + refl_sig.power)
    assert total_power_out == pytest.approx(total_power_in, rel=1e-6)

    # Wavelength-specified filter resolves consistent frequency parameters
    obpf_wave = sld.OpticalBandpassFilter(
        wavelength_bandwidth=0.4,
        relative_central_wavelength=-0.2,
    )
    obpf_wave(sig)
    params = obpf_wave.parameters
    assert params["frequency_bandwidth"] > 0.0
    assert params["relative_central_frequency"] > 0.0  # negative d_lambda -> positive d_nu

    # Plotting in GHz and nm
    ax_ghz = obpf.plot(x_units="GHz", show_transmission=True, show_reflection=True)
    assert len(ax_ghz.lines) == 3  # transmission, reflection, center vertical line
    ax_nm = obpf.plot(x_units="nm")
    assert ax_nm.get_xlabel() == "Wavelength offset, nm"
    plt.close("all")


def test_optics_validation_errors() -> None:
    """Verify invalid parameters raise InvalidParameterError or RuntimeError."""
    with pytest.raises(InvalidParameterError):
        sld.Beamsplitter(transmission=1.5)
    with pytest.raises(InvalidParameterError):
        sld.Beamsplitter()(input1=None, input2=None)
    with pytest.raises(InvalidParameterError):
        sld.MZI(time_delay=-0.1)
    with pytest.raises(InvalidParameterError):
        sld.OpticalBandpassFilter(frequency_bandwidth=10.0, wavelength_bandwidth=0.1)
    with pytest.raises(InvalidParameterError):
        sld.OpticalBandpassFilter(relative_central_frequency=5.0, relative_central_wavelength=0.1)

    uninitialized_filter = sld.OpticalBandpassFilter()
    with pytest.raises(RuntimeError):
        _ = uninitialized_filter.transmission_signal

def test_cw_detuning_power_ratio_and_oil_boundaries() -> None:
    """Verify CW detuning, power ratio, and OIL stability boundary extraction."""
    master = sld.Laser(threshold_current=10.0, central_wavelength=1549.98)
    slave = sld.Laser(threshold_current=10.0, central_wavelength=1550.00)

    df = sld.cw_lasers_detuning(master, slave, master_pump_current=20.0, slave_pump_current=20.0, units="frequency")
    dl = sld.cw_lasers_detuning(master, slave, master_pump_current=20.0, slave_pump_current=20.0, units="wavelength")
    assert df > 0.0  # shorter master wavelength -> higher frequency
    assert dl < 0.0

    pr_lin = sld.cw_lasers_power_ratio(master, slave, master_pump_current=30.0, slave_pump_current=20.0, units="linear")
    pr_db = sld.cw_lasers_power_ratio(master, slave, master_pump_current=30.0, slave_pump_current=20.0, units="dB")
    assert pr_lin > 1.0
    assert pr_db == pytest.approx(10.0 * np.log10(pr_lin))

    oil = sld.OILBoundaries(
        slave_laser=slave,
        master_laser=master,
        slave_pump_current=20.0,
        master_pump_current=20.0,
        power_ratio_units="linear",
        min_power_ratio=0.001,
        max_power_ratio=1.0,
        min_detuning=-10.0,
        max_detuning=10.0,
        grid_points=80,
    )
    assert oil.high_frequency_boundary.shape == (80, 2)
    assert oil.low_frequency_boundary.shape == (80, 2)
    assert oil.inner_boundary.shape[1] == 2
    assert oil.inner_boundary.shape[0] > 0

    ax = oil.plot()
    assert len(ax.lines) >= 3
    plt.close("all")

