"""Time-domain signal data structures for pump currents and optical fields."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Union

import numpy as np

from simlad.constants import SPEED_OF_LIGHT
from simlad.exceptions import InvalidParameterError


class Signal(ABC):
    """Abstract base class for uniformly or non-uniformly sampled time-domain signals."""

    def __init__(self, time_grid: np.ndarray, values: np.ndarray) -> None:
        t_arr = np.asarray(time_grid, dtype=np.float64)
        if t_arr.ndim != 1 or t_arr.size < 2:
            raise InvalidParameterError(
                "time_grid must be a 1D array with at least 2 time points."
            )
        if not np.all(np.isfinite(t_arr)):
            raise InvalidParameterError("time_grid must contain only finite values.")
        if np.any(np.diff(t_arr) <= 0.0):
            raise InvalidParameterError("time_grid must be strictly increasing.")

        if values.ndim != 1 or values.shape != t_arr.shape:
            raise InvalidParameterError(
                f"Signal array shape {values.shape} must match time_grid shape {t_arr.shape}."
            )
        if not np.all(np.isfinite(values)):
            raise InvalidParameterError("Signal values must contain only finite numbers.")

        self._time_grid = t_arr
        self._values = values

    @property
    def time_grid(self) -> np.ndarray:
        """Time grid in ns."""
        return self._time_grid

    @property
    def dt(self) -> float:
        """Time step in ns (computed from the first two grid points)."""
        return float(self._time_grid[1] - self._time_grid[0])

    @property
    def t_min(self) -> float:
        """Start time of the signal in ns."""
        return float(self._time_grid[0])

    @property
    def t_max(self) -> float:
        """End time (duration) of the signal in ns (exclusive upper bound)."""
        return float(self._time_grid[-1] + self.dt)

    def __len__(self) -> int:
        return int(self._time_grid.size)

    def _slice_indices(self, t_min: float, t_max: Optional[float]) -> Tuple[int, int]:
        """Validate half-open time bounds [t_min, t_max) and return slice indices [start, stop)."""
        end_time = self.t_max if t_max is None else float(t_max)
        start_time = float(t_min)

        if start_time < self.t_min or end_time > self.t_max + 1e-12 * self.dt or end_time <= start_time:
            raise InvalidParameterError(
                f"Invalid cut interval [{start_time}, {end_time}) for signal "
                f"spanning [{self.t_min}, {self.t_max}) ns."
            )

        idx_start = int(np.searchsorted(self._time_grid, start_time - 1e-12 * self.dt, side="left"))
        idx_end = int(np.searchsorted(self._time_grid, end_time - 1e-12 * self.dt, side="left"))
        if idx_end - idx_start < 2:
            raise InvalidParameterError("Cut interval contains fewer than 2 grid points.")
        return idx_start, idx_end

    @abstractmethod
    def cut(self, t_min: float = 0.0, t_max: Optional[float] = None) -> Signal:
        """Return a new signal cropped to [t_min, t_max] with time shifted to start at 0."""


class PumpSignal(Signal):
    """Electrical pump current signal I(t) in mA."""

    def __init__(self, time_grid: np.ndarray, current: np.ndarray) -> None:
        i_arr = np.asarray(current, dtype=np.float64)
        super().__init__(time_grid, i_arr)

    @property
    def current(self) -> np.ndarray:
        """Pump current waveform in mA."""
        return self._values

    @current.setter
    def current(self, value: np.ndarray) -> None:
        i_arr = np.asarray(value, dtype=np.float64)
        if i_arr.shape != self._time_grid.shape or not np.all(np.isfinite(i_arr)):
            raise InvalidParameterError(
                "New current array must be finite and match time_grid shape."
            )
        self._values = i_arr

    def at(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Evaluate pump current at arbitrary time(s) t (in ns) via linear interpolation."""
        return np.interp(t, self._time_grid, self._values)

    def cut(self, t_min: float = 0.0, t_max: Optional[float] = None) -> PumpSignal:
        """Return a cropped PumpSignal with time grid shifted to start at 0 ns."""
        i0, i1 = self._slice_indices(t_min, t_max)
        new_t = self._time_grid[i0:i1] - self._time_grid[i0]
        return PumpSignal(time_grid=new_t, current=self._values[i0:i1].copy())

    def __add__(self, other: PumpSignal) -> PumpSignal:
        """Combine two pump signals (replaces CombinePumpSignals)."""
        if not isinstance(other, PumpSignal):
            return NotImplemented

        if np.array_equal(self._time_grid, other._time_grid):
            return PumpSignal(self._time_grid.copy(), self._values + other._values)

        # Align onto the finer half-open grid covering the union of time intervals
        dt = min(self.dt, other.dt)
        t_start = min(self.t_min, other.t_min)
        t_end = max(self.t_max, other.t_max)
        n_pts = max(2, int(np.round((t_end - t_start) / dt)))
        common_t = t_start + np.arange(n_pts, dtype=np.float64) * dt

        i1 = np.interp(common_t, self._time_grid, self._values, left=self._values[0], right=self._values[-1])
        i2 = np.interp(common_t, other._time_grid, other._values, left=other._values[0], right=other._values[-1])
        return PumpSignal(common_t, i1 + i2)

    def __repr__(self) -> str:
        return (
            f"PumpSignal(n_points={len(self)}, dt={self.dt:.4g} ns, "
            f"t_max={self.t_max:.4g} ns, current_range=[{self.current.min():.3g}, {self.current.max():.3g}] mA)"
        )


class LaserSignal(Signal):
    """Complex slowly varying optical field envelope E(t) in sqrt(mW)."""

    def __init__(
        self,
        time_grid: np.ndarray,
        complex_field: np.ndarray,
        central_wavelength: float = 1550.0,
    ) -> None:
        e_arr = np.asarray(complex_field, dtype=np.complex128)
        super().__init__(time_grid, e_arr)
        self.central_wavelength = central_wavelength

    @property
    def complex_field(self) -> np.ndarray:
        """Complex optical field envelope E(t) = sqrt(P(t)) * exp(-i * phi(t))."""
        return self._values

    @complex_field.setter
    def complex_field(self, value: np.ndarray) -> None:
        e_arr = np.asarray(value, dtype=np.complex128)
        if e_arr.shape != self._time_grid.shape or not np.all(np.isfinite(e_arr)):
            raise InvalidParameterError(
                "New complex_field array must be finite and match time_grid shape."
            )
        self._values = e_arr

    @property
    def central_wavelength(self) -> float:
        """Reference central wavelength in nm."""
        return self._central_wavelength

    @central_wavelength.setter
    def central_wavelength(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
            raise InvalidParameterError(
                f"central_wavelength must be strictly positive, got {value!r}."
            )
        self._central_wavelength = float(value)

    @property
    def central_frequency(self) -> float:
        """Reference central frequency in GHz (read-only)."""
        return SPEED_OF_LIGHT / self._central_wavelength

    @property
    def power(self) -> np.ndarray:
        """Instantaneous optical power P(t) = |E(t)|^2 in mW (read-only)."""
        return np.abs(self._values) ** 2

    @property
    def phase(self) -> np.ndarray:
        """Wrapped optical phase phi(t) = -arg(E(t)) in rad (read-only)."""
        return -np.angle(self._values)

    @property
    def unwrapped_phase(self) -> np.ndarray:
        """Continuous unwrapped optical phase in rad (read-only)."""
        return np.unwrap(self.phase)

    def cut(self, t_min: float = 0.0, t_max: Optional[float] = None) -> LaserSignal:
        """Return a cropped LaserSignal with time grid shifted to start at 0 ns."""
        i0, i1 = self._slice_indices(t_min, t_max)
        new_t = self._time_grid[i0:i1] - self._time_grid[i0]
        return LaserSignal(
            time_grid=new_t,
            complex_field=self._values[i0:i1].copy(),
            central_wavelength=self._central_wavelength,
        )

    def __mul__(self, factor: Union[float, complex, np.ndarray]) -> LaserSignal:
        """Scale or phase-modulate the complex optical field (e.g., attenuation or phase shift)."""
        if isinstance(factor, (int, float, complex, np.ndarray)):
            return LaserSignal(
                time_grid=self._time_grid.copy(),
                complex_field=self._values * factor,
                central_wavelength=self._central_wavelength,
            )
        return NotImplemented

    def __rmul__(self, factor: Union[float, complex, np.ndarray]) -> LaserSignal:
        return self.__mul__(factor)

    def __repr__(self) -> str:
        return (
            f"LaserSignal(n_points={len(self)}, dt={self.dt:.4g} ns, "
            f"t_max={self.t_max:.4g} ns, central_wavelength={self.central_wavelength:.4g} nm)"
        )
