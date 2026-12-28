"""High-level laser dynamics simulator interface wrapping Numba rate equation solvers."""

from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np

from simlad.constants import ELEMENTARY_CHARGE, PLANCK_CONSTANT, SPEED_OF_LIGHT
from simlad.exceptions import InvalidParameterError
from simlad.models.laser import Laser
from simlad.models.signals import LaserSignal, PumpSignal
from simlad.models.simulation import SimulationData
from simlad.solvers.rate_equations import (
    solve_deterministic_rate_equations,
    solve_stochastic_rate_equations,
)

DeterministicMethod = Literal["euler", "rk4"]
StochasticMethod = Literal["euler_maruyama", "srk"]
OutputType = Literal["signal", "data"]


def _normalize_deterministic_method(method: str) -> int:
    m = method.lower().strip()
    if m in ("euler", "expliciteuler"):
        return 1
    if m in ("rk4", "explicitrungekutta"):
        return 2
    raise InvalidParameterError(
        f"Unknown deterministic method {method!r}. Expected 'euler' or 'rk4'."
    )


def _normalize_stochastic_method(method: str) -> int:
    m = method.lower().strip()
    if m in ("euler_maruyama", "eulermaruyama"):
        return 1
    if m in ("srk", "stochasticrungekutta"):
        return 2
    raise InvalidParameterError(
        f"Unknown stochastic method {method!r}. Expected 'euler_maruyama' or 'srk'."
    )


class LDSimulator:
    """Single-mode semiconductor laser dynamics simulator.

    Wraps Numba-compiled ODE/SDE rate equation solvers and handles time-grid
    alignment, optical injection interpolation, Langevin noise generation,
    and packaging results into `LaserSignal` or `SimulationData`.
    """

    def __init__(
        self,
        dt: float = 0.001,
        deterministic_method: DeterministicMethod = "euler",
        stochastics: bool = False,
        stochastic_method: StochasticMethod = "euler_maruyama",
        seed: Optional[int] = None,
        photon_floor: float = 1.0e-6,
        coupling_coefficient: float = 100.0,
        temperature_effects: bool = False,
    ) -> None:
        self.dt = dt
        self.deterministic_method = deterministic_method
        self.stochastics = stochastics
        self.stochastic_method = stochastic_method
        self.seed = seed
        self.photon_floor = photon_floor
        self.coupling_coefficient = coupling_coefficient
        self.temperature_effects = temperature_effects

    # --- Validated properties ---

    @property
    def dt(self) -> float:
        """Integration step size in ns."""
        return self._dt

    @dt.setter
    def dt(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
            raise InvalidParameterError(f"dt must be > 0, got {value!r}.")
        self._dt = float(value)

    @property
    def deterministic_method(self) -> DeterministicMethod:
        """Deterministic integration method ('euler' or 'rk4')."""
        return self._deterministic_method

    @deterministic_method.setter
    def deterministic_method(self, value: str) -> None:
        code = _normalize_deterministic_method(value)
        self._deterministic_method = "euler" if code == 1 else "rk4"

    @property
    def stochastics(self) -> bool:
        """Whether Langevin spontaneous emission and carrier noise is enabled."""
        return self._stochastics

    @stochastics.setter
    def stochastics(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise InvalidParameterError(f"stochastics must be a bool, got {value!r}.")
        self._stochastics = value

    @property
    def stochastic_method(self) -> StochasticMethod:
        """Stochastic integration method ('euler_maruyama' or 'srk')."""
        return self._stochastic_method

    @stochastic_method.setter
    def stochastic_method(self, value: str) -> None:
        code = _normalize_stochastic_method(value)
        self._stochastic_method = "euler_maruyama" if code == 1 else "srk"

    @property
    def seed(self) -> Optional[int]:
        """Random seed for reproducible stochastic simulations (None for random)."""
        return self._seed

    @seed.setter
    def seed(self, value: Optional[int]) -> None:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise InvalidParameterError(
                f"seed must be a non-negative integer or None, got {value!r}."
            )
        self._seed = value

    @property
    def photon_floor(self) -> float:
        """Minimum floor value used to regularize photon/power variable."""
        return self._photon_floor

    @photon_floor.setter
    def photon_floor(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0.0:
            raise InvalidParameterError(f"photon_floor must be >= 0, got {value!r}.")
        self._photon_floor = float(value)

    @property
    def coupling_coefficient(self) -> float:
        """Optical injection coupling coefficient in GHz."""
        return self._coupling_coefficient

    @coupling_coefficient.setter
    def coupling_coefficient(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0.0:
            raise InvalidParameterError(
                f"coupling_coefficient must be >= 0, got {value!r}."
            )
        self._coupling_coefficient = float(value)

    @property
    def temperature_effects(self) -> bool:
        """Whether active-region thermal transients and thermal chirp are enabled."""
        return self._temperature_effects

    @temperature_effects.setter
    def temperature_effects(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise InvalidParameterError(
                f"temperature_effects must be a bool, got {value!r}."
            )
        self._temperature_effects = value

    # --- Simulation execution ---

    def run(
        self,
        laser: Laser,
        pump_signal: PumpSignal,
        injected_signal: Optional[LaserSignal] = None,
        output: OutputType = "data",
    ) -> Union[SimulationData, LaserSignal]:
        """Run rate equation simulation for the given laser and pump signal.

        Parameters
        ----------
        laser : Laser
            Semiconductor laser object with physical parameters and initial conditions.
        pump_signal : PumpSignal
            Pump current waveform I(t) in mA.
        injected_signal : LaserSignal, optional
            External master laser optical field injected into the cavity.
        output : {'data', 'signal'}, default='data'
            Return full `SimulationData` container or only `LaserSignal`.
        """
        if not isinstance(laser, Laser):
            raise InvalidParameterError(f"Expected a Laser instance, got {type(laser).__name__}.")
        if not isinstance(pump_signal, PumpSignal):
            raise InvalidParameterError(
                f"Expected a PumpSignal instance, got {type(pump_signal).__name__}."
            )
        if injected_signal is not None and not isinstance(injected_signal, LaserSignal):
            raise InvalidParameterError(
                f"Expected a LaserSignal or None for injected_signal, got {type(injected_signal).__name__}."
            )
        if output not in ("data", "signal"):
            raise InvalidParameterError(
                f"output must be 'data' or 'signal', got {output!r}."
            )

        dt = self._dt
        t_max = pump_signal.t_max
        if dt >= t_max:
            raise InvalidParameterError(
                f"Integration step dt ({dt} ns) must be smaller than pump_signal.t_max ({t_max} ns)."
            )

        # Uniform integration grid matching Range[0, tmax - dt, dt] in Mathematica
        t_grid = np.arange(0.0, t_max, dt, dtype=np.float64)
        if t_grid.size < 2:
            raise InvalidParameterError("Time grid has fewer than 2 points; decrease dt.")

        # Convert pump current from mA to C/ns (1 mA = 1e-12 C/ns)
        if np.array_equal(pump_signal.time_grid, t_grid):
            pump_c_per_ns = np.ascontiguousarray(pump_signal.current * 1.0e-12, dtype=np.float64)
        else:
            pump_c_per_ns = np.ascontiguousarray(
                np.interp(t_grid, pump_signal.time_grid, pump_signal.current) * 1.0e-12,
                dtype=np.float64,
            )

        # Prepare optical injection arrays
        injection_on = injected_signal is not None
        if injection_on and injected_signal is not None:
            d_omega_inj = (
                2.0 * np.pi * SPEED_OF_LIGHT / injected_signal.central_wavelength
                - 2.0 * np.pi * SPEED_OF_LIGHT / laser.central_wavelength
            )
            if np.array_equal(injected_signal.time_grid, t_grid):
                e_m = injected_signal.complex_field
            else:
                e_m = np.interp(t_grid, injected_signal.time_grid, injected_signal.complex_field)
            p_m_arr = np.ascontiguousarray(np.abs(e_m) ** 2, dtype=np.float64)
            phi_m_arr = np.ascontiguousarray(-np.angle(e_m), dtype=np.float64)
        else:
            d_omega_inj = 0.0
            p_m_arr = np.zeros_like(t_grid)
            phi_m_arr = np.zeros_like(t_grid)

        # Derived constants and initial power P0 (mW)
        n_th = laser.threshold_carrier_number
        n_0 = laser.transparency_carrier_number
        cs_p = (
            laser.extraction_efficiency
            * PLANCK_CONSTANT
            * SPEED_OF_LIGHT
            / (2.0 * laser.central_wavelength * laser.confinement_factor * laser.photon_lifetime)
            * 1.0e21
        )
        cs_n = (
            laser.central_wavelength
            / (laser.extraction_efficiency * PLANCK_CONSTANT * SPEED_OF_LIGHT)
            * 1.0e-21
        )
        p0 = laser.initial_photon_number * cs_p

        if not self._stochastics:
            method_code = _normalize_deterministic_method(self._deterministic_method)
            state = solve_deterministic_rate_equations(
                t_grid=t_grid,
                pump_c_per_ns=pump_c_per_ns,
                p_m_arr=p_m_arr,
                phi_m_arr=phi_m_arr,
                dt=dt,
                p0=p0,
                phi0=laser.initial_phase,
                n0_init=laser.initial_carrier_number,
                d_ta0=0.0,
                d_tj0=0.0,
                e_charge=ELEMENTARY_CHARGE,
                tau_ph=laser.photon_lifetime,
                tau_e=laser.carrier_lifetime,
                gamma_p=laser.gain_compression_factor,
                alpha=laser.henry_factor,
                c_sp=laser.spontaneous_emission_factor,
                lambda_nm=laser.central_wavelength,
                eta_in=laser.internal_quantum_efficiency,
                tau_theta=laser.temperature_rise_time,
                r_theta=laser.thermal_resistance,
                r_load=laser.ohmic_resistance,
                kappa_nu=laser.frequency_shift_thermal_coefficient,
                tc_th=laser.threshold_characteristic_temperature,
                tc_tr=laser.transparency_characteristic_temperature,
                n_th=n_th,
                n_0=n_0,
                i_th_ma=laser.threshold_current,
                cs_p=cs_p,
                cs_n=cs_n,
                k_inj=self._coupling_coefficient,
                d_omega_inj=d_omega_inj,
                q_floor=self._photon_floor,
                temp_on=self._temperature_effects,
                injection_on=injection_on,
                method_code=method_code,
            )
        else:
            stoch_code = _normalize_stochastic_method(self._stochastic_method)
            rng = np.random.default_rng(self._seed)
            dw_mat = np.sqrt(dt) * rng.standard_normal((t_grid.size - 1, 3))
            state = solve_stochastic_rate_equations(
                t_grid=t_grid,
                pump_c_per_ns=pump_c_per_ns,
                p_m_arr=p_m_arr,
                phi_m_arr=phi_m_arr,
                dw_mat=dw_mat,
                dt=dt,
                p0=p0,
                phi0=laser.initial_phase,
                n0_init=laser.initial_carrier_number,
                d_ta0=0.0,
                d_tj0=0.0,
                e_charge=ELEMENTARY_CHARGE,
                tau_ph=laser.photon_lifetime,
                tau_e=laser.carrier_lifetime,
                gamma_p=laser.gain_compression_factor,
                alpha=laser.henry_factor,
                c_sp=laser.spontaneous_emission_factor,
                lambda_nm=laser.central_wavelength,
                eta_in=laser.internal_quantum_efficiency,
                tau_theta=laser.temperature_rise_time,
                r_theta=laser.thermal_resistance,
                r_load=laser.ohmic_resistance,
                kappa_nu=laser.frequency_shift_thermal_coefficient,
                tc_th=laser.threshold_characteristic_temperature,
                tc_tr=laser.transparency_characteristic_temperature,
                n_th=n_th,
                n_0=n_0,
                i_th_ma=laser.threshold_current,
                cs_p=cs_p,
                cs_n=cs_n,
                k_inj=self._coupling_coefficient,
                d_omega_inj=d_omega_inj,
                q_floor=self._photon_floor,
                temp_on=self._temperature_effects,
                injection_on=injection_on,
                method_code=stoch_code,
            )

        p_vals = np.maximum(state[:, 0], 0.0)
        phi_vals = state[:, 1]
        n_vals = state[:, 2]
        d_ta_vals = state[:, 3]
        d_tj_vals = state[:, 4]

        # Reconstruct complex field E(t) = sqrt(P(t)) * exp(-i * phi(t))
        e_vals = np.sqrt(p_vals) * np.exp(-1j * phi_vals)

        if output == "signal":
            return LaserSignal(
                time_grid=t_grid,
                complex_field=e_vals,
                central_wavelength=laser.central_wavelength,
            )

        q_vals = p_vals / cs_p
        d_phi = np.diff(phi_vals) / (2.0 * np.pi * dt)
        freq_vals = np.append(d_phi, d_phi[-1])

        temperature: Optional[np.ndarray] = None
        if self._temperature_effects:
            t_th = laser.ambient_temperature + laser.thermal_resistance * (
                1.24 / (1.0e-3 * laser.central_wavelength)
                * 1.0e-3
                * laser.threshold_current
                * (1.0 - laser.internal_quantum_efficiency)
                + 1.0e-6 * laser.ohmic_resistance * laser.threshold_current ** 2
            )
            temperature = t_th + d_ta_vals + d_tj_vals

        return SimulationData(
            time_grid=t_grid,
            carrier_number=n_vals,
            phase=phi_vals,
            photon_number=q_vals,
            lasing_frequency=freq_vals,
            complex_field=e_vals,
            central_wavelength=laser.central_wavelength,
            temperature=temperature,
        )

    def __repr__(self) -> str:
        return (
            f"LDSimulator(dt={self._dt}, deterministic_method={self._deterministic_method!r}, "
            f"stochastics={self._stochastics}, stochastic_method={self._stochastic_method!r}, "
            f"temperature_effects={self._temperature_effects})"
        )


def simulate(
    laser: Laser,
    pump_signal: PumpSignal,
    dt: float = 0.001,
    deterministic_method: DeterministicMethod = "euler",
    stochastics: bool = False,
    stochastic_method: StochasticMethod = "euler_maruyama",
    seed: Optional[int] = None,
    photon_floor: float = 1.0e-6,
    injected_signal: Optional[LaserSignal] = None,
    coupling_coefficient: float = 100.0,
    temperature_effects: bool = False,
    output: OutputType = "data",
) -> Union[SimulationData, LaserSignal]:
    """Convenience function to run a single laser rate equation simulation."""
    simulator = LDSimulator(
        dt=dt,
        deterministic_method=deterministic_method,
        stochastics=stochastics,
        stochastic_method=stochastic_method,
        seed=seed,
        photon_floor=photon_floor,
        coupling_coefficient=coupling_coefficient,
        temperature_effects=temperature_effects,
    )
    return simulator.run(
        laser=laser,
        pump_signal=pump_signal,
        injected_signal=injected_signal,
        output=output,
    )
#Alias for users familiar with LaserDynamica (Mathematica)
LDSimulation = simulate