"""Unit tests for Numba rate equation solvers and LDSimulator."""

import numpy as np
import pytest

import simlad as sld
from simlad.constants import ELEMENTARY_CHARGE, PLANCK_CONSTANT, SPEED_OF_LIGHT
from simlad.exceptions import InvalidParameterError


def _analytical_cw_photon_number(laser: sld.Laser, pump_current_ma: float) -> float:
    """Compute exact steady-state intracavity photon number Q_s from CW rate equations."""
    e = ELEMENTARY_CHARGE
    c = SPEED_OF_LIGHT
    h = PLANCK_CONSTANT

    i_pump = pump_current_ma * 1e-12
    i_th = laser.threshold_current * 1e-12
    i_0 = laser.transparency_current * 1e-12

    gamma = laser.confinement_factor
    tau_ph = laser.photon_lifetime
    gamma_p = laser.gain_compression_factor
    lam = laser.central_wavelength
    eta = laser.extraction_efficiency

    gamma_q = gamma_p * eta * h * c / (2.0 * lam * gamma * tau_ph) * 1e18
    q_tilde = gamma * tau_ph / e * (i_th - i_0)

    b_val = np.sqrt(
        1.0
        + (gamma_q * q_tilde) ** 2
        + 2.0 * gamma * tau_ph / e * (i_pump - i_0) * gamma_q
    )
    a_val = b_val - 1.0 - q_tilde * gamma_q
    return float(gamma * tau_ph / e * (i_pump - i_th) - q_tilde * a_val)


def test_cw_steady_state_matches_analytical_formula() -> None:
    """Verify steady-state photon number and power match exact analytical CW solution."""
    laser = sld.Laser(
        threshold_current=10.0,
        transparency_current=9.0,
        gain_compression_factor=10.0,
    )
    dt = 0.0001
    t = np.arange(0.0, 10.0, dt)
    pump_ma = 25.0
    pump = sld.PumpSignal(t, np.full_like(t, pump_ma))

    data = sld.simulate(laser, pump, dt=dt, deterministic_method="rk4")
    assert isinstance(data, sld.SimulationData)

    q_expected = _analytical_cw_photon_number(laser, pump_ma)
    q_simulated = float(np.mean(data.photon_number[-5000:]))
    assert q_simulated == pytest.approx(q_expected, rel=1e-3)

    # Verify relaxation oscillations occurred during turn-on (overshoot above steady state)
    assert np.max(data.photon_number) > 1.2 * q_expected




def test_euler_and_rk4_consistency() -> None:
    """Verify Explicit Euler and RK4 converge to the same trajectory at fine time steps."""
    laser = sld.Laser(threshold_current=10.0, henry_factor=5.0)
    pump = sld.regular_pump_signal(
        period=2.0,
        pulse_width=0.8,
        t_max=3.0,
        dt=0.0001,
        bias_current=8.0,
        peak_to_peak_current=20.0,
    )

    res_euler = sld.simulate(laser, pump, dt=0.0001, deterministic_method="euler")
    res_rk4 = sld.simulate(laser, pump, dt=0.0001, deterministic_method="rk4")

    assert isinstance(res_euler, sld.SimulationData)
    assert isinstance(res_rk4, sld.SimulationData)

    # Compare peak power, pulse energy, and carrier dynamics
    assert np.max(res_euler.power) == pytest.approx(np.max(res_rk4.power), rel=2.5e-2)
    assert np.trapezoid(res_euler.power, res_euler.time_grid) == pytest.approx(
        np.trapezoid(res_rk4.power, res_rk4.time_grid), rel=1e-2
    )
    np.testing.assert_allclose(res_euler.carrier_number, res_rk4.carrier_number, rtol=2e-3)




def test_output_signal_mode() -> None:
    """Verify output='signal' returns a valid LaserSignal matching SimulationData field."""
    laser = sld.Laser()
    t = np.arange(0.0, 2.0, 0.001)
    pump = sld.PumpSignal(t, np.full_like(t, 20.0))

    sim = sld.LDSimulator(dt=0.001, deterministic_method="rk4")
    data = sim.run(laser, pump, output="data")
    sig = sim.run(laser, pump, output="signal")

    assert isinstance(data, sld.SimulationData)
    assert isinstance(sig, sld.LaserSignal)
    assert sig.central_wavelength == laser.central_wavelength
    np.testing.assert_allclose(sig.complex_field, data.complex_field)


def test_stochastic_solvers_and_reproducibility() -> None:
    """Verify Euler-Maruyama and SRK stochastic solvers, seed reproducibility, and noise variance."""
    laser = sld.Laser(spontaneous_emission_factor=1e-4)
    t = np.arange(0.0, 4.0, 0.001)
    pump = sld.PumpSignal(t, np.full_like(t, 15.0))

    # Reproducibility with identical seed
    em1 = sld.simulate(
        laser, pump, dt=0.001, stochastics=True, stochastic_method="euler_maruyama", seed=123
    )
    em2 = sld.simulate(
        laser, pump, dt=0.001, stochastics=True, stochastic_method="euler_maruyama", seed=123
    )
    assert isinstance(em1, sld.SimulationData)
    assert isinstance(em2, sld.SimulationData)
    np.testing.assert_allclose(em1.power, em2.power)
    np.testing.assert_allclose(em1.phase, em2.phase)

    # Different seed produces distinct stochastic trajectory
    em3 = sld.simulate(
        laser, pump, dt=0.001, stochastics=True, stochastic_method="euler_maruyama", seed=456
    )
    assert isinstance(em3, sld.SimulationData)
    assert not np.allclose(em1.phase, em3.phase)

    # Stochastic Runge-Kutta (Platen scheme) runs cleanly and exhibits phase diffusion
    srk = sld.simulate(
        laser, pump, dt=0.001, stochastics=True, stochastic_method="srk", seed=123
    )
    assert isinstance(srk, sld.SimulationData)
    assert np.all(np.isfinite(srk.power))
    assert np.std(srk.lasing_frequency[-1000:]) > 0.0


def test_temperature_effects_heating_and_chirp() -> None:
    """Verify active region heating and thermal red-shift when temperature_effects=True."""
    laser = sld.Laser(
        threshold_current=10.0,
        thermal_resistance=150.0,
        temperature_rise_time=5.0,
        frequency_shift_thermal_coefficient=12.0,
    )
    t = np.arange(0.0, 10.0, 0.002)
    pump = sld.PumpSignal(t, np.full_like(t, 40.0))  # Strong pumping above threshold

    data_iso = sld.simulate(laser, pump, dt=0.002, temperature_effects=False)
    data_therm = sld.simulate(laser, pump, dt=0.002, temperature_effects=True)

    assert isinstance(data_iso, sld.SimulationData)
    assert isinstance(data_therm, sld.SimulationData)
    assert data_iso.temperature is None
    assert data_therm.temperature is not None

    # Active region temperature must increase over time above initial threshold temperature
    assert data_therm.temperature[-1] > data_therm.temperature[0]

    # Thermal red-shift lowers instantaneous lasing frequency compared to isothermal case
    assert data_therm.lasing_frequency[-1] < data_iso.lasing_frequency[-1]


def test_optical_injection_locking() -> None:
    """Verify optical injection locks slave laser frequency to detuned master laser."""
    slave = sld.Laser(threshold_current=10.0, central_wavelength=1550.0, henry_factor=3.0)
    t = np.arange(0.0, 8.0, 0.001)
    pump = sld.PumpSignal(t, np.full_like(t, 20.0))

    # Free-running slave laser steady-state frequency offset
    free_run = sld.simulate(slave, pump, dt=0.001, deterministic_method="rk4")
    assert isinstance(free_run, sld.SimulationData)
    nu_free = float(np.mean(free_run.lasing_frequency[-1000:]))

    # Master laser detuned by +2 GHz relative to slave reference wavelength
    # Lambda_M < Lambda_S gives Domega_inj = 2*pi*c*(1/lam_M - 1/lam_S) > 0
    detuning_ghz = 2.0
    lambda_m = SPEED_OF_LIGHT / (SPEED_OF_LIGHT / 1550.0 + detuning_ghz)
    master_field = np.full(t.shape, 1.0 + 0.0j, dtype=np.complex128)
    master_sig = sld.LaserSignal(t, master_field, central_wavelength=lambda_m)

    locked = sld.simulate(
        slave,
        pump,
        dt=0.001,
        deterministic_method="rk4",
        injected_signal=master_sig,
        coupling_coefficient=100.0,
    )
    assert isinstance(locked, sld.SimulationData)
    nu_locked = float(np.mean(locked.lasing_frequency[-1000:]))

    # Under injection locking, instantaneous frequency offset dphi/(2*pi*dt) equals detuning_ghz
    assert nu_locked != pytest.approx(nu_free, abs=0.5)
    assert nu_locked == pytest.approx(detuning_ghz, abs=0.05)


def test_simulator_validation_errors() -> None:
    """Verify invalid simulator configurations raise InvalidParameterError."""
    with pytest.raises(InvalidParameterError):
        sld.LDSimulator(dt=-0.001)
    with pytest.raises(InvalidParameterError):
        sld.LDSimulator(deterministic_method="adams_bashforth")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        sld.LDSimulator(stochastic_method="milstein")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        sld.LDSimulator(seed=-5)

    laser = sld.Laser()
    pump = sld.regular_pump_signal(t_max=1.0, dt=0.01)
    with pytest.raises(InvalidParameterError):
        sld.simulate(laser, pump, dt=2.0)  # dt >= t_max
