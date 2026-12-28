"""Data container, export utilities, and quick plotting for laser simulation results."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Literal, Optional, Tuple, Union

import numpy as np

from simlad.exceptions import InvalidParameterError, SimladError
from simlad.models.signals import LaserSignal

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    import pandas as pd
    from simlad.models.laser import Laser

# Color palette matching LaserDynamica.m
_COLOR_DARK_BLUE = "#004f9f"
_COLOR_RED = "#e73431"
_COLOR_ORANGE = "#f9b104"


class SimulationData:
    """Container for time-domain laser rate equation simulation results.

    Provides NumPy array accessors, conversion to `LaserSignal`, CSV/DataFrame
    export, and convenience plotting methods replacing Mathematica *Monitor functions.
    """

    def __init__(
        self,
        time_grid: np.ndarray,
        carrier_number: np.ndarray,
        phase: np.ndarray,
        photon_number: np.ndarray,
        lasing_frequency: np.ndarray,
        complex_field: np.ndarray,
        central_wavelength: float = 1550.0,
        temperature: Optional[np.ndarray] = None,
    ) -> None:
        t_arr = np.asarray(time_grid, dtype=np.float64)
        if t_arr.ndim != 1 or t_arr.size < 2:
            raise InvalidParameterError("time_grid must be a 1D array with at least 2 points.")

        n_arr = np.asarray(carrier_number, dtype=np.float64)
        phi_arr = np.asarray(phase, dtype=np.float64)
        q_arr = np.asarray(photon_number, dtype=np.float64)
        freq_arr = np.asarray(lasing_frequency, dtype=np.float64)
        e_arr = np.asarray(complex_field, dtype=np.complex128)

        for name, arr in (
            ("carrier_number", n_arr),
            ("phase", phi_arr),
            ("photon_number", q_arr),
            ("lasing_frequency", freq_arr),
            ("complex_field", e_arr),
        ):
            if arr.shape != t_arr.shape:
                raise InvalidParameterError(
                    f"Array '{name}' shape {arr.shape} must match time_grid shape {t_arr.shape}."
                )

        temp_arr: Optional[np.ndarray] = None
        if temperature is not None:
            temp_arr = np.asarray(temperature, dtype=np.float64)
            if temp_arr.shape != t_arr.shape:
                raise InvalidParameterError(
                    f"Array 'temperature' shape {temp_arr.shape} must match time_grid shape {t_arr.shape}."
                )

        if central_wavelength <= 0.0:
            raise InvalidParameterError(
                f"central_wavelength must be > 0, got {central_wavelength}."
            )

        self._time_grid = t_arr
        self._carrier_number = n_arr
        self._phase = phi_arr
        self._photon_number = q_arr
        self._lasing_frequency = freq_arr
        self._complex_field = e_arr
        self._central_wavelength = float(central_wavelength)
        self._temperature = temp_arr

    # --- Properties ---

    @property
    def time_grid(self) -> np.ndarray:
        """Simulation time grid in ns."""
        return self._time_grid

    @property
    def dt(self) -> float:
        """Time step in ns."""
        return float(self._time_grid[1] - self._time_grid[0])

    @property
    def carrier_number(self) -> np.ndarray:
        """Carrier number N(t) in the active region (dimensionless)."""
        return self._carrier_number

    @property
    def phase(self) -> np.ndarray:
        """Unwrapped optical field phase phi(t) in rad."""
        return self._phase

    @property
    def wrapped_phase(self) -> np.ndarray:
        """Wrapped optical field phase -arg(E(t)) in [-pi, pi] rad."""
        return -np.angle(self._complex_field)

    @property
    def photon_number(self) -> np.ndarray:
        """Intracavity photon number Q(t) (dimensionless)."""
        return self._photon_number

    @property
    def power(self) -> np.ndarray:
        """Output optical power P(t) = |E(t)|^2 in mW."""
        return np.abs(self._complex_field) ** 2

    @property
    def lasing_frequency(self) -> np.ndarray:
        """Instantaneous lasing frequency offset in GHz."""
        return self._lasing_frequency

    @property
    def complex_field(self) -> np.ndarray:
        """Complex slowly varying optical field envelope E(t) in sqrt(mW)."""
        return self._complex_field

    @property
    def central_wavelength(self) -> float:
        """Reference central wavelength in nm."""
        return self._central_wavelength

    @property
    def temperature(self) -> Optional[np.ndarray]:
        """Active region temperature T(t) in K, or None if temperature effects were disabled."""
        return self._temperature

    @property
    def has_temperature(self) -> bool:
        """True if temperature dynamics data is present."""
        return self._temperature is not None

    def __len__(self) -> int:
        return int(self._time_grid.size)

    # --- Conversion & Export ---

    def to_laser_signal(self) -> LaserSignal:
        """Convert simulation output into a `LaserSignal` object for optical components."""
        return LaserSignal(
            time_grid=self._time_grid.copy(),
            complex_field=self._complex_field.copy(),
            central_wavelength=self._central_wavelength,
        )

    def to_dict(self) -> Dict[str, np.ndarray]:
        """Return all simulation time series as a dictionary of 1D NumPy arrays."""
        data: Dict[str, np.ndarray] = {
            "time_grid": self._time_grid,
            "carrier_number": self._carrier_number,
            "phase": self._phase,
            "photon_number": self._photon_number,
            "lasing_frequency": self._lasing_frequency,
            "complex_field": self._complex_field,
        }
        if self._temperature is not None:
            data["temperature"] = self._temperature
        return data

    def to_dataframe(self) -> pd.DataFrame:
        """Export simulation results to a `pandas.DataFrame` (splits complex field into Re/Im)."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise SimladError(
                "pandas is required for to_dataframe(). Install it via `pip install pandas`."
            ) from exc

        cols: Dict[str, np.ndarray] = {
            "time_ns": self._time_grid,
            "carrier_number": self._carrier_number,
            "phase_rad": self._phase,
            "photon_number": self._photon_number,
            "lasing_frequency_GHz": self._lasing_frequency,
            "complex_field_re": np.real(self._complex_field),
            "complex_field_im": np.imag(self._complex_field),
        }
        if self._temperature is not None:
            cols["temperature_K"] = self._temperature
        return pd.DataFrame(cols)

    def to_csv(self, file_path: Union[str, Path]) -> Path:
        """Save simulation data to a CSV file (replaces Mathematica `SaveData`)."""
        path = Path(file_path)
        headers = [
            "XGrid",
            "CarrierNumber",
            "Phase",
            "PhotonNumber",
            "LasingFrequency",
            "ComplexFieldRe",
            "ComplexFieldIm",
        ]
        columns = [
            self._time_grid,
            self._carrier_number,
            self._phase,
            self._photon_number,
            self._lasing_frequency,
            np.real(self._complex_field),
            np.imag(self._complex_field),
        ]
        if self._temperature is not None:
            headers.append("Temperature")
            columns.append(self._temperature)

        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for row in zip(*columns):
                writer.writerow(row)
        return path

    # --- Plotting methods (replacing *Monitor functions) ---

    @staticmethod
    def _get_axes(ax: Optional[Axes], figsize: Tuple[float, float] = (7.5, 4.0)) -> Axes:
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        return ax

    def plot_photons(
        self,
        ax: Optional[Axes] = None,
        xlim: Optional[Tuple[float, float]] = None,
        ylim: Optional[Tuple[float, float]] = None,
    ) -> Axes:
        """Plot intracavity photon number Q(t) versus time."""
        ax = self._get_axes(ax)
        ax.plot(self._time_grid, self._photon_number, color=_COLOR_DARK_BLUE, lw=1.5)
        ax.set_xlabel("Time, ns")
        ax.set_ylabel("Photon number")
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.25)
        return ax

    def plot_carriers(
        self,
        laser: Optional[Laser] = None,
        ax: Optional[Axes] = None,
        xlim: Optional[Tuple[float, float]] = None,
        ylim: Optional[Tuple[float, float]] = None,
    ) -> Axes:
        """Plot carrier number N(t) (in units of 10^7), with optional N_th and N_0 reference lines."""
        ax = self._get_axes(ax)
        ax.plot(self._time_grid, 1e-7 * self._carrier_number, color=_COLOR_DARK_BLUE, lw=1.5)

        if laser is not None:
            n_th = 1e-7 * laser.threshold_carrier_number
            n_0 = 1e-7 * laser.transparency_carrier_number
            ax.axhline(n_th, color=_COLOR_RED, linestyle="--", lw=1.5, label=r"$N_{\mathrm{th}}$")
            ax.axhline(n_0, color=_COLOR_ORANGE, linestyle="-.", lw=1.5, label=r"$N_0$")
            ax.legend()

        ax.set_xlabel("Time, ns")
        ax.set_ylabel(r"Carrier number, $\times 10^7$")
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.25)
        return ax

    def plot_phase(
        self,
        wrapped: bool = False,
        ax: Optional[Axes] = None,
        xlim: Optional[Tuple[float, float]] = None,
        ylim: Optional[Tuple[float, float]] = None,
        ) -> Axes:
        """Plot wrapped or unwrapped optical phase versus time."""
        ax = self._get_axes(ax)
        y_vals = self.wrapped_phase if wrapped else self._phase
        ax.plot(self._time_grid, y_vals, color=_COLOR_DARK_BLUE, lw=1.5)
        ax.set_xlabel("Time, ns")
        ax.set_ylabel("Phase, rad")
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.25)
        return ax

    def plot_frequency(
        self,
        ax: Optional[Axes] = None,
        xlim: Optional[Tuple[float, float]] = None,
        ylim: Optional[Tuple[float, float]] = None,
        ) -> Axes:
        """Plot instantaneous lasing frequency offset (GHz) versus time."""
        ax = self._get_axes(ax)
        ax.plot(self._time_grid, self._lasing_frequency, color=_COLOR_DARK_BLUE, lw=1.5)
        ax.set_xlabel("Time, ns")
        ax.set_ylabel("Lasing frequency, GHz")
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.25)
        return ax

    def plot_temperature(
        self,
        laser: Optional[Laser] = None,
        units: Literal["K", "C"] = "K",
        mode: Literal["absolute", "difference"] = "absolute",
        ax: Optional[Axes] = None,
        xlim: Optional[Tuple[float, float]] = None,
        ylim: Optional[Tuple[float, float]] = None,
    ) -> Axes:
        """Plot active region temperature T(t) or temperature difference DeltaT = T - T_th."""
        if self._temperature is None:
            raise SimladError(
                "Temperature data is absent. Run simulation with temperature_effects=True."
            )
        if units not in ("K", "C"):
            raise InvalidParameterError(f"units must be 'K' or 'C', got {units!r}.")
        if mode not in ("absolute", "difference"):
            raise InvalidParameterError(
                f"mode must be 'absolute' or 'difference', got {mode!r}."
            )

        ax = self._get_axes(ax)
        y_vals = self._temperature.copy()

        if mode == "absolute":
            if units == "C":
                y_vals = y_vals - 273.15
                y_label = "Temperature, °C"
            else:
                y_label = "Temperature, K"
        else:
            if laser is None:
                raise InvalidParameterError(
                    "laser must be provided when mode='difference' to compute T_th."
                )
            t_th = laser.ambient_temperature + laser.thermal_resistance * (
                1.24 / (1e-3 * laser.central_wavelength)
                * 1e-3
                * laser.threshold_current
                * (1.0 - laser.internal_quantum_efficiency)
                + 1e-6 * laser.ohmic_resistance * laser.threshold_current ** 2
            )
            y_vals = y_vals - t_th
            y_label = r"$\Delta T$, K" if units == "K" else r"$\Delta T$, °C"

        ax.plot(self._time_grid, y_vals, color=_COLOR_DARK_BLUE, lw=1.5)
        ax.set_xlabel("Time, ns")
        ax.set_ylabel(y_label)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.25)
        return ax

    def plot_all(self, laser: Optional[Laser] = None) -> Figure:
        """Create a multi-panel summary figure of all simulated quantities."""
        import matplotlib.pyplot as plt

        n_rows = 5 if self.has_temperature else 4
        fig, axes = plt.subplots(n_rows, 1, figsize=(8, 2.5 * n_rows), sharex=True)

        self.plot_photons(ax=axes[0])
        self.plot_carriers(laser=laser, ax=axes[1])
        self.plot_phase(ax=axes[2])
        self.plot_frequency(ax=axes[3])
        if self.has_temperature:
            self.plot_temperature(laser=laser, ax=axes[4])

        # Keep xlabel only on the bottom subplot
        for ax in axes[:-1]:
            ax.set_xlabel("")

        fig.tight_layout()
        return fig

    def __repr__(self) -> str:
        return (
            f"SimulationData(n_points={len(self)}, dt={self.dt:.4g} ns, "
            f"t_max={self._time_grid[-1]:.4g} ns, has_temperature={self.has_temperature})"
        )
