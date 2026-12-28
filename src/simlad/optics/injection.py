"""Optical injection locking (OIL) steady-state formulas and stability boundaries."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, List, Literal, Optional, Tuple

import numpy as np

from simlad.constants import ELEMENTARY_CHARGE, PLANCK_CONSTANT, SPEED_OF_LIGHT
from simlad.exceptions import InvalidParameterError
from simlad.models.laser import Laser

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_COLOR_DARK_BLUE = "#004f9f"
_COLOR_RED = "#e73431"


def _cw_steady_state_quantities(
    laser: Laser, pump_current_ma: float
) -> Tuple[float, float, float]:
    """Compute steady-state (Q_s, A_factor, active_wavelength_nm) for a CW laser."""
    if not isinstance(laser, Laser):
        raise InvalidParameterError(f"Expected a Laser instance, got {type(laser).__name__}.")
    if isinstance(pump_current_ma, bool) or not isinstance(pump_current_ma, (int, float)):
        raise InvalidParameterError(
            f"pump_current_ma must be a real number, got {type(pump_current_ma).__name__}."
        )
    if pump_current_ma < laser.threshold_current:
        raise InvalidParameterError(
            f"Pump current ({pump_current_ma} mA) must be >= threshold_current "
            f"({laser.threshold_current} mA)."
        )

    i_pump = float(pump_current_ma) * 1.0e-12
    i_th = laser.threshold_current * 1.0e-12
    i_0 = laser.transparency_current * 1.0e-12

    gamma = laser.confinement_factor
    tau_ph = laser.photon_lifetime
    gamma_p = laser.gain_compression_factor
    alpha = laser.henry_factor
    lam = laser.central_wavelength
    eta = laser.extraction_efficiency

    gamma_q = gamma_p * eta * PLANCK_CONSTANT * SPEED_OF_LIGHT / (2.0 * lam * gamma * tau_ph) * 1.0e18
    q_tilde = gamma * tau_ph / ELEMENTARY_CHARGE * (i_th - i_0)

    b_val = math.sqrt(
        1.0
        + (gamma_q * q_tilde) ** 2
        + 2.0 * gamma * tau_ph / ELEMENTARY_CHARGE * (i_pump - i_0) * gamma_q
    )
    a_val = b_val - 1.0 - q_tilde * gamma_q
    q_s = gamma * tau_ph / ELEMENTARY_CHARGE * (i_pump - i_th) - q_tilde * a_val

    omega_act = 2.0 * math.pi * SPEED_OF_LIGHT / lam + 0.5 * alpha / tau_ph * a_val
    lam_act = 2.0 * math.pi * SPEED_OF_LIGHT / omega_act
    return q_s, a_val, lam_act


def cw_lasers_detuning(
    master_laser: Laser,
    slave_laser: Laser,
    master_pump_current: float = 20.0,
    slave_pump_current: float = 20.0,
    units: Literal["frequency", "wavelength"] = "frequency",
) -> float:
    """Compute steady-state frequency (GHz) or wavelength (nm) detuning between master and slave lasers.

    Note: `detuning > 0` in frequency units when `omega_master > omega_slave`
    (equivalently `detuning < 0` in wavelength units when `lambda_master < lambda_slave`).
    """
    _, a_slave, lam_act_slave = _cw_steady_state_quantities(slave_laser, slave_pump_current)
    _, a_master, lam_act_master = _cw_steady_state_quantities(master_laser, master_pump_current)

    d_omega = (
        2.0 * math.pi * SPEED_OF_LIGHT / master_laser.central_wavelength
        - 2.0 * math.pi * SPEED_OF_LIGHT / slave_laser.central_wavelength
        + 0.5 * master_laser.henry_factor / master_laser.photon_lifetime * a_master
        - 0.5 * slave_laser.henry_factor / slave_laser.photon_lifetime * a_slave
    )

    if units == "frequency":
        return float(d_omega / (2.0 * math.pi))
    if units == "wavelength":
        d_lambda = lam_act_slave * lam_act_master / (2.0 * math.pi * SPEED_OF_LIGHT) * d_omega
        return float(-d_lambda)
    raise InvalidParameterError(
        f"Unknown units {units!r}. Expected 'frequency' or 'wavelength'."
    )


def cw_lasers_power_ratio(
    master_laser: Laser,
    slave_laser: Laser,
    master_pump_current: float = 20.0,
    slave_pump_current: float = 20.0,
    units: Literal["linear", "dB"] = "linear",
) -> float:
    """Compute steady-state master-to-slave power ratio (linear or in dB)."""
    q_s, _, _ = _cw_steady_state_quantities(slave_laser, slave_pump_current)
    q_m, _, _ = _cw_steady_state_quantities(master_laser, master_pump_current)

    if q_s <= 0.0:
        raise InvalidParameterError("Slave laser steady-state photon number must be > 0.")

    ratio = (q_m / q_s) * math.sqrt(
        slave_laser.extraction_efficiency
        * master_laser.confinement_factor
        * master_laser.photon_lifetime
        * master_laser.central_wavelength
        / (
            master_laser.extraction_efficiency
            * slave_laser.confinement_factor
            * slave_laser.photon_lifetime
            * slave_laser.central_wavelength
        )
    )

    if units == "linear":
        return float(ratio)
    if units in ("dB", "decibels"):
        if ratio <= 0.0:
            raise InvalidParameterError("Cannot convert non-positive power ratio to dB.")
        return float(10.0 * math.log10(ratio))
    raise InvalidParameterError(f"Unknown units {units!r}. Expected 'linear' or 'dB'.")


class OILBoundaries:
    """Optical Injection Locking (OIL) stability region and boundary calculator."""

    def __init__(
        self,
        slave_laser: Laser,
        master_laser: Laser,
        slave_pump_current: float = 20.0,
        master_pump_current: float = 20.0,
        coupling_coefficient: float = 100.0,
        power_ratio_units: Literal["linear", "dB"] = "linear",
        min_power_ratio: float = 0.001,
        max_power_ratio: float = 1.0,
        min_detuning: float = -10.0,
        max_detuning: float = 10.0,
        grid_points: int = 200,
    ) -> None:
        if not isinstance(slave_laser, Laser) or not isinstance(master_laser, Laser):
            raise InvalidParameterError("slave_laser and master_laser must be Laser instances.")
        if coupling_coefficient < 0.0:
            raise InvalidParameterError(
                f"coupling_coefficient must be >= 0, got {coupling_coefficient}."
            )
        if power_ratio_units not in ("linear", "dB"):
            raise InvalidParameterError(
                f"power_ratio_units must be 'linear' or 'dB', got {power_ratio_units!r}."
            )
        if min_power_ratio >= max_power_ratio:
            raise InvalidParameterError("min_power_ratio must be < max_power_ratio.")
        if power_ratio_units == "linear" and min_power_ratio <= 0.0:
            raise InvalidParameterError("min_power_ratio must be > 0 when power_ratio_units='linear'.")
        if min_detuning >= max_detuning:
            raise InvalidParameterError("min_detuning must be < max_detuning.")
        if grid_points < 10:
            raise InvalidParameterError("grid_points must be >= 10.")

        self.slave_laser = slave_laser
        self.master_laser = master_laser
        self.slave_pump_current = float(slave_pump_current)
        self.master_pump_current = float(master_pump_current)
        self.coupling_coefficient = float(coupling_coefficient)
        self.power_ratio_units: Literal["linear", "dB"] = power_ratio_units
        self.min_power_ratio = float(min_power_ratio)
        self.max_power_ratio = float(max_power_ratio)
        self.min_detuning = float(min_detuning)
        self.max_detuning = float(max_detuning)
        self.grid_points = int(grid_points)

        self._compute()

    def _to_linear_power(self, x: np.ndarray) -> np.ndarray:
        if self.power_ratio_units == "linear":
            return x
        return np.power(10.0, x / 10.0)

    def _evaluate_hopf_characteristic(self, x_grid: np.ndarray, y_grid: np.ndarray) -> np.ndarray:
        """Vectorized evaluation of the Hopf bifurcation boundary function f(x, y) = 0."""
        sl = self.slave_laser
        n_th = sl.threshold_carrier_number
        n_0 = sl.transparency_carrier_number
        gamma = sl.confinement_factor
        tau_e = sl.carrier_lifetime
        tau_ph = sl.photon_lifetime
        alpha = sl.henry_factor
        kinj = self.coupling_coefficient

        mu = (1.0e-12 * self.slave_pump_current * tau_e - ELEMENTARY_CHARGE * n_0) / (
            ELEMENTARY_CHARGE * (n_th - n_0)
        )
        kappa = 0.5 / tau_ph
        g = 1.0 / tau_e

        p_lin = self._to_linear_power(x_grid)
        sqrt_p = np.sqrt(p_lin)
        p_32 = np.power(p_lin, 1.5)

        radicand = -4.0 * (np.pi ** 2) * (y_grid ** 2) + p_lin * (1.0 + alpha ** 2) * (kinj ** 2)
        with np.errstate(invalid="ignore"):
            a_term = np.sqrt(np.where(radicand >= 0.0, radicand, np.nan))

        one_p_a2 = 1.0 + alpha ** 2
        numer_base = one_p_a2 * kappa * (-1.0 + mu) - 2.0 * alpha * np.pi * y_grid + a_term
        denom_base = kappa + (alpha ** 2) * kappa + 2.0 * alpha * np.pi * y_grid - a_term

        term1 = (2.0 * (one_p_a2 ** 3) * (g ** 2) * (gamma ** 2) * kappa * p_32 * (numer_base ** 2)) / (
            denom_base ** 2
        )

        term2 = (
            2.0
            * (one_p_a2 ** 2)
            * g
            * (gamma ** 2)
            * numer_base
            * (
                -4.0 * (np.pi ** 2) * p_32 * (y_grid ** 2)
                - 2.0 * alpha * np.pi * p_lin * y_grid * ((g + 2.0 * kappa) * sqrt_p + sqrt_p * a_term)
                + p_32
                * (
                    one_p_a2 * (kinj ** 2) * p_lin
                    - (-1.0 + alpha ** 2) * kappa * a_term
                    + g * (kappa + (alpha ** 2) * kappa + a_term)
                )
            )
        ) / denom_base

        term3 = (gamma ** 2) * (
            4.0 * (-1.0 + alpha ** 4) * g * (np.pi ** 2) * p_32 * (y_grid ** 2)
            + one_p_a2
            * p_32
            * (
                -2.0 * alpha * np.pi * (g ** 2 - 2.0 * (kinj ** 2) * p_lin) * y_grid
                - 2.0 * (alpha ** 3) * np.pi * (g ** 2 + (kinj ** 2) * p_lin) * y_grid
                + (g ** 2) * a_term
                + (alpha ** 2) * (g ** 2 + (kinj ** 2) * p_lin) * a_term
                + 2.0 * g * ((-2.0 * alpha * np.pi * y_grid + a_term) ** 2)
                + ((-2.0 * alpha * np.pi * y_grid + a_term) ** 3) / one_p_a2
                )
                + 2.0
                * np.pi
                * p_lin
                * y_grid
                * (
                -2.0 * alpha * one_p_a2 * g * sqrt_p * a_term
                + 2.0
                * np.pi
                * sqrt_p
                * y_grid
                * (2.0 * alpha * (-3.0 + alpha ** 2) * np.pi * y_grid + (1.0 - 3.0 * alpha ** 2) * a_term)
                )
                + one_p_a2
                * p_32
                * (
                one_p_a2 * (kinj ** 2) * p_lin * (2.0 * g - 2.0 * alpha * np.pi * y_grid + a_term)
                + g
                * (
                4.0 * (-1.0 + alpha ** 2) * (np.pi ** 2) * (y_grid ** 2)
                + one_p_a2 * g * a_term
                - 2.0 * alpha * np.pi * y_grid * (g + (alpha ** 2) * g + 2.0 * a_term)
                )
                )
                )
        return (term1 + term2 + term3) / ((one_p_a2 ** 3) * (gamma ** 2) * p_32)

    def _compute(self) -> None:
        """Compute outer saddle-node boundaries, inner Hopf contour, and operating point."""
        import matplotlib.pyplot as plt

        x_vals = np.linspace(self.min_power_ratio, self.max_power_ratio, self.grid_points)
        p_lin = self._to_linear_power(x_vals)
        alpha = self.slave_laser.henry_factor
        kinj = self.coupling_coefficient

        y_upper = kinj * math.sqrt(1.0 + alpha ** 2) * np.sqrt(p_lin) / (2.0 * np.pi)
        y_lower = -y_upper

        self._high_freq_boundary = np.column_stack((x_vals, y_upper))
        self._low_freq_boundary = np.column_stack((x_vals, y_lower))

        # Extract zero-level contour of the inner Hopf boundary
        y_vals = np.linspace(self.min_detuning, self.max_detuning, self.grid_points)
        xx, yy = np.meshgrid(x_vals, y_vals)
        zz = self._evaluate_hopf_characteristic(xx, yy)

        fig, ax = plt.subplots()
        cs = ax.contour(xx, yy, zz, levels=[0.0])
        segments: List[np.ndarray] = [seg for seg in cs.allsegs[0] if len(seg) > 0]
        plt.close(fig)

        self._inner_boundary_segments = segments
        self._inner_boundary = np.vstack(segments) if segments else np.empty((0, 2), dtype=np.float64)

        actual_detuning = cw_lasers_detuning(
            master_laser=self.master_laser,
            slave_laser=self.slave_laser,
            master_pump_current=self.master_pump_current,
            slave_pump_current=self.slave_pump_current,
            units="frequency",
        )
        actual_ratio = cw_lasers_power_ratio(
            master_laser=self.master_laser,
            slave_laser=self.slave_laser,
            master_pump_current=self.master_pump_current,
            slave_pump_current=self.slave_pump_current,
            units=self.power_ratio_units,
        )
        self._actual_point = (actual_ratio, actual_detuning)

    @property
    def high_frequency_boundary(self) -> np.ndarray:
        """Coordinates (N, 2) of the upper locking boundary [power_ratio, detuning_GHz]."""
        return self._high_freq_boundary

    @property
    def low_frequency_boundary(self) -> np.ndarray:
        """Coordinates (N, 2) of the lower locking boundary [power_ratio, detuning_GHz]."""
        return self._low_freq_boundary

    @property
    def inner_boundary(self) -> np.ndarray:
        """Coordinates (M, 2) of the inner Hopf stability boundary [power_ratio, detuning_GHz]."""
        return self._inner_boundary

    @property
    def actual_point(self) -> Tuple[float, float]:
        """Actual operating point (master_slave_power_ratio, frequency_detuning_GHz)."""
        return self._actual_point

    def plot(
        self,
        ax: Optional[Axes] = None,
        show_actual_point: bool = True,
    ) -> Axes:
        """Plot the optical injection locking diagram with outer/inner boundaries and operating point."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7.5, 5.0))

        ax.plot(
            self._high_freq_boundary[:, 0],
            self._high_freq_boundary[:, 1],
            color=_COLOR_DARK_BLUE,
            linestyle="--",
            lw=1.5,
            label="Locking boundaries",
        )
        ax.plot(
            self._low_freq_boundary[:, 0],
            self._low_freq_boundary[:, 1],
            color=_COLOR_DARK_BLUE,
            linestyle="--",
            lw=1.5,
        )

        for idx, seg in enumerate(self._inner_boundary_segments):
            ax.plot(
                seg[:, 0],
                seg[:, 1],
                color="black",
                lw=1.5,
                label="Hopf stability boundary" if idx == 0 else None,
            )

        if show_actual_point:
            ax.plot(
                self._actual_point[0],
                self._actual_point[1],
                marker="*",
                markersize=14,
                color=_COLOR_RED,
                linestyle="None",
                label="Operating point",
            )

        x_unit_label = "linear" if self.power_ratio_units == "linear" else "dB"
        ax.set_xlabel(f"Master/Slave Power Ratio ({x_unit_label})")
        ax.set_ylabel(r"Detuning ($\Delta\Omega / 2\pi$), GHz")
        ax.set_xlim(self.min_power_ratio, self.max_power_ratio)
        ax.set_ylim(self.min_detuning, self.max_detuning)
        ax.legend()
        ax.grid(True, alpha=0.25)
        return ax

    def __repr__(self) -> str:
        return (
            f"OILBoundaries(units={self.power_ratio_units!r}, "
            f"actual_point=({self._actual_point[0]:.4g}, {self._actual_point[1]:.4g} GHz))"
        )
