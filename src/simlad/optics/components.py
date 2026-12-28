"""Passive optical components: Beamsplitter, Mach-Zehnder Interferometer, and Bandpass Filter."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, Optional, Tuple

import numpy as np
from scipy import fft as sp_fft

from simlad.constants import SPEED_OF_LIGHT
from simlad.exceptions import InvalidParameterError
from simlad.models.signals import LaserSignal

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_COLOR_DARK_BLUE = "#004f9f"

def _validate_finite_real(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InvalidParameterError(f"{name} must be a finite real number, got {value!r}.")
    return float(value)

class Beamsplitter:
    """Two-port lossless optical beamsplitter with configurable transmission and phase shift."""

    def __init__(
        self,
        transmission: float = 0.5,
        phase_shift: float = 0.5 * np.pi,
    ) -> None:
        self.transmission = transmission
        self.phase_shift = phase_shift

    @property
    def transmission(self) -> float:
        """Power transmission coefficient T in [0, 1]."""
        return self._transmission

    @transmission.setter
    def transmission(self, value: float) -> None:
        val = _validate_finite_real("transmission", value)
        if val < 0.0 or val > 1.0:
            raise InvalidParameterError(f"transmission must be in, got {val}.")
        self._transmission = val

    @property
    def phase_shift(self) -> float:
        """Coupling phase shift in rad."""
        return self._phase_shift

    @phase_shift.setter
    def phase_shift(self, value: float) -> None:
        self._phase_shift = _validate_finite_real("phase_shift", value)

    def process(
        self,
        input1: Optional[LaserSignal] = None,
        input2: Optional[LaserSignal] = None,
    ) -> Tuple[LaserSignal, LaserSignal]:
        """Compute the two output optical signals (output1, output2)."""
        if input1 is None and input2 is None:
            raise InvalidParameterError(
                "At least one of input1 or input2 must be a LaserSignal."
            )
        if input1 is not None and not isinstance(input1, LaserSignal):
            raise InvalidParameterError(
                f"input1 must be a LaserSignal or None, got {type(input1).__name__}."
            )
        if input2 is not None and not isinstance(input2, LaserSignal):
            raise InvalidParameterError(
                f"input2 must be a LaserSignal or None, got {type(input2).__name__}."
            )

        if input1 is not None and input2 is not None:
            t_grid = input1.time_grid
            e_in1 = input1.complex_field
            lambda1 = input1.central_wavelength
            lambda2 = input2.central_wavelength

            if np.array_equal(input2.time_grid, t_grid):
                e_in2 = input2.complex_field
            else:
                e_in2 = np.interp(t_grid, input2.time_grid, input2.complex_field)
        elif input1 is not None:
            t_grid = input1.time_grid
            e_in1 = input1.complex_field
            lambda1 = input1.central_wavelength
            e_in2 = np.zeros_like(e_in1)
            lambda2 = lambda1
        else:
            assert input2 is not None
            t_grid = input2.time_grid
            e_in2 = input2.complex_field
            lambda2 = input2.central_wavelength
            e_in1 = np.zeros_like(e_in2)
            lambda1 = lambda2

        sqrt_t = math.sqrt(self._transmission)
        sqrt_r = math.sqrt(1.0 - self._transmission)
        exp_phi = np.exp(1j * self._phase_shift)
        exp_conj_phi = np.exp(-1j * self._phase_shift)

        # Shift input2 envelope to input1 carrier frequency if wavelengths differ
        if lambda1 != lambda2:
            df = SPEED_OF_LIGHT / lambda2 - SPEED_OF_LIGHT / lambda1
            e_in2_shifted = e_in2 * np.exp(-1j * 2.0 * np.pi * df * t_grid)
        else:
            e_in2_shifted = e_in2

        e_out1 = sqrt_t * e_in1 + exp_phi * sqrt_r * e_in2_shifted
        e_out2 = -exp_conj_phi * sqrt_r * e_in1 + sqrt_t * e_in2_shifted

        out1 = LaserSignal(t_grid.copy(), e_out1, central_wavelength=lambda1)
        out2 = LaserSignal(t_grid.copy(), e_out2, central_wavelength=lambda1)
        return out1, out2

    def __call__(
        self,
        input1: Optional[LaserSignal] = None,
        input2: Optional[LaserSignal] = None,
    ) -> Tuple[LaserSignal, LaserSignal]:
        return self.process(input1=input1, input2=input2)

    def __repr__(self) -> str:
        return f"Beamsplitter(transmission={self._transmission}, phase_shift={self._phase_shift})"

class MZI:
    """Asymmetric Mach-Zehnder Interferometer formed by two 50/50 beamsplitters."""

    def __init__(
        self,
        time_delay: float = 0.0,
        phase_shift: float = 0.0,
    ) -> None:
        self.time_delay = time_delay
        self.phase_shift = phase_shift
        self._bs = Beamsplitter(transmission=0.5, phase_shift=0.5 * np.pi)

    @property
    def time_delay(self) -> float:
        """Relative optical time delay in the second arm in ns (>= 0)."""
        return self._time_delay

    @time_delay.setter
    def time_delay(self, value: float) -> None:
        val = _validate_finite_real("time_delay", value)
        if val < 0.0:
            raise InvalidParameterError(f"time_delay must be >= 0, got {val}.")
        self._time_delay = val

    @property
    def phase_shift(self) -> float:
        """Optical phase shift applied to the first arm in rad."""
        return self._phase_shift

    @phase_shift.setter
    def phase_shift(self, value: float) -> None:
        self._phase_shift = _validate_finite_real("phase_shift", value)

    def process(
        self,
        input1: Optional[LaserSignal] = None,
        input2: Optional[LaserSignal] = None,
    ) -> Tuple[LaserSignal, LaserSignal]:
        """Propagate optical signal(s) through the MZI and return (output1, output2)."""
        arm1_in, arm2_in = self._bs(input1=input1, input2=input2)

        t_orig = arm1_in.time_grid
        dt = arm1_in.dt
        lambda0 = arm1_in.central_wavelength

        if self._time_delay > 0.0:
            t_max_ext = arm1_in.t_max + self._time_delay
            n_ext = max(2, int(np.round(t_max_ext / dt)))
            t_ext = np.arange(n_ext, dtype=np.float64) * dt

            e1_ext = np.interp(
                t_ext, t_orig, arm1_in.complex_field, left=0.0 + 0.0j, right=0.0 + 0.0j
            )
            e2_ext = np.interp(
                t_ext - self._time_delay,
                t_orig,
                arm2_in.complex_field,
                left=0.0 + 0.0j,
                right=0.0 + 0.0j,
            )
        else:
            t_ext = t_orig.copy()
            e1_ext = arm1_in.complex_field.copy()
            e2_ext = arm2_in.complex_field.copy()

        # Apply phase shift to arm 1
        e1_ext = e1_ext * np.exp(-1j * self._phase_shift)

        arm1_out = LaserSignal(t_ext, e1_ext, central_wavelength=lambda0)
        arm2_out = LaserSignal(t_ext, e2_ext, central_wavelength=lambda0)
        return self._bs(input1=arm1_out, input2=arm2_out)

    def __call__(
        self,
        input1: Optional[LaserSignal] = None,
        input2: Optional[LaserSignal] = None,
    ) -> Tuple[LaserSignal, LaserSignal]:
        return self.process(input1=input1, input2=input2)

    def __repr__(self) -> str:
        return f"MZI(time_delay={self._time_delay}, phase_shift={self._phase_shift})"

class OpticalBandpassFilter:
    """4th-order Butterworth optical bandpass filter with transmission and reflection ports."""

    def __init__(
        self,
        frequency_bandwidth: Optional[float] = None,
        wavelength_bandwidth: Optional[float] = None,
        relative_central_frequency: Optional[float] = None,
        relative_central_wavelength: Optional[float] = None,
        phase_response: bool = False,
    ) -> None:
        if frequency_bandwidth is not None and wavelength_bandwidth is not None:
            raise InvalidParameterError(
                "Specify either frequency_bandwidth or wavelength_bandwidth, not both."
            )
        if relative_central_frequency is not None and relative_central_wavelength is not None:
            raise InvalidParameterError(
                "Specify either relative_central_frequency or relative_central_wavelength, not both."
            )
        if not isinstance(phase_response, bool):
            raise InvalidParameterError(
                f"phase_response must be a bool, got {phase_response!r}."
            )

        self._freq_bw_spec: Optional[float] = None
        self._wave_bw_spec: Optional[float] = None
        self._rel_freq_spec: Optional[float] = None
        self._rel_wave_spec: Optional[float] = None

        if frequency_bandwidth is not None:
            val = _validate_finite_real("frequency_bandwidth", frequency_bandwidth)
            if val <= 0.0:
                raise InvalidParameterError(f"frequency_bandwidth must be > 0, got {val}.")
            self._freq_bw_spec = val
        elif wavelength_bandwidth is not None:
            val = _validate_finite_real("wavelength_bandwidth", wavelength_bandwidth)
            if val <= 0.0:
                raise InvalidParameterError(f"wavelength_bandwidth must be > 0, got {val}.")
            self._wave_bw_spec = val
        else:
            self._freq_bw_spec = 100.0  # Default 100 GHz

        if relative_central_frequency is not None:
            self._rel_freq_spec = _validate_finite_real(
                "relative_central_frequency", relative_central_frequency
            )
        elif relative_central_wavelength is not None:
            self._rel_wave_spec = _validate_finite_real(
                "relative_central_wavelength", relative_central_wavelength
            )
        else:
            self._rel_freq_spec = 0.0

        self.phase_response = phase_response

        # Populated after `.process(signal)` / `filter(signal)` call
        self._transmission_signal: Optional[LaserSignal] = None
        self._reflection_signal: Optional[LaserSignal] = None
        self._frequency_grid: Optional[np.ndarray] = None
        self._transmission_response: Optional[np.ndarray] = None
        self._reflection_response: Optional[np.ndarray] = None
        self._resolved_params: Optional[dict] = None

    @property
    def transmission_signal(self) -> LaserSignal:
        """Filtered optical signal exiting the transmission port."""
        if self._transmission_signal is None:
            raise RuntimeError("Call the filter on a LaserSignal first before accessing outputs.")
        return self._transmission_signal

    @property
    def reflection_signal(self) -> LaserSignal:
        """Complementary optical signal exiting the reflection port."""
        if self._reflection_signal is None:
            raise RuntimeError("Call the filter on a LaserSignal first before accessing outputs.")
        return self._reflection_signal

    @property
    def frequency_grid(self) -> np.ndarray:
        """Centered frequency offset grid in GHz."""
        if self._frequency_grid is None:
            raise RuntimeError("Call the filter on a LaserSignal first.")
        return self._frequency_grid

    @property
    def transmission_response(self) -> np.ndarray:
        """Power transmission transfer function |H_T(f)|^2."""
        if self._transmission_response is None:
            raise RuntimeError("Call the filter on a LaserSignal first.")
        return self._transmission_response

    @property
    def reflection_response(self) -> np.ndarray:
        """Power reflection transfer function |H_R(f)|^2 = 1 - |H_T(f)|^2."""
        if self._reflection_response is None:
            raise RuntimeError("Call the filter on a LaserSignal first.")
        return self._reflection_response

    @property
    def parameters(self) -> dict:
        """Resolved filter center and bandwidth parameters in both GHz and nm."""
        if self._resolved_params is None:
            raise RuntimeError("Call the filter on a LaserSignal first.")
        return dict(self._resolved_params)

    @staticmethod
    def _butterworth4_transfer(freqs: np.ndarray, center_freq: float, bandwidth: float) -> np.ndarray:
        """Complex frequency response H(f) of a 4th-order Butterworth bandpass filter."""
        # Normalized frequency u = (f - f0) / (BW / 2)
        u = 2.0 * (freqs - center_freq) / bandwidth
        # Analog 4th-order Butterworth prototype poles: s = -i * u
        s = -1j * u
        p1 = s * s + 2.0 * math.cos(math.pi / 8.0) * s + 1.0
        p2 = s * s + 2.0 * math.cos(3.0 * math.pi / 8.0) * s + 1.0
        return 1.0 / (p1 * p2)

    def process(self, laser_signal: LaserSignal) -> Tuple[LaserSignal, LaserSignal]:
        """Filter `laser_signal` and return `(transmission_signal, reflection_signal)`."""
        if not isinstance(laser_signal, LaserSignal):
            raise InvalidParameterError(
                f"Expected a LaserSignal instance, got {type(laser_signal).__name__}."
            )

        t_grid = laser_signal.time_grid
        e_vals = laser_signal.complex_field
        lambda0 = laser_signal.central_wavelength
        dt = laser_signal.dt
        n_pts = len(laser_signal)

        freqs = sp_fft.fftshift(sp_fft.fftfreq(n_pts, d=dt))  # GHz
        spectrum = sp_fft.fftshift(sp_fft.ifft(e_vals))

        # Resolve center detuning (nu0p in GHz, lambda0p in nm)
        if self._rel_freq_spec is not None:
            nu0p = self._rel_freq_spec
            lambda0p = -(lambda0 ** 2) * nu0p / (SPEED_OF_LIGHT + lambda0 * nu0p)
        else:
            assert self._rel_wave_spec is not None
            lambda0p = self._rel_wave_spec
            nu0p = -SPEED_OF_LIGHT * lambda0p / (lambda0 * (lambda0 + lambda0p))

        # Resolve bandwidth (d_nu in GHz, d_lambda in nm)
        lam_center = lambda0 + lambda0p
        if self._freq_bw_spec is not None:
            d_nu = self._freq_bw_spec
            d_lambda = abs(
                2.0 * (-SPEED_OF_LIGHT + math.sqrt(SPEED_OF_LIGHT ** 2 + (d_nu * lam_center) ** 2)) / d_nu
            )
        else:
            assert self._wave_bw_spec is not None
            d_lambda = self._wave_bw_spec
            d_nu = abs((4.0 * SPEED_OF_LIGHT * d_lambda) / (d_lambda ** 2 - 4.0 * lam_center ** 2))

        h_t = self._butterworth4_transfer(freqs, center_freq=nu0p, bandwidth=d_nu)
        h_t_eff = h_t if self.phase_response else np.abs(h_t)

        t_power_resp = np.abs(h_t) ** 2
        r_power_resp = np.clip(1.0 - t_power_resp, 0.0, 1.0)

        if self.phase_response:
            h_r_eff = np.sqrt(r_power_resp) * np.exp(1j * np.angle(h_t))
        else:
            h_r_eff = np.sqrt(r_power_resp)

        e_trans = sp_fft.fft(sp_fft.ifftshift(spectrum * h_t_eff))
        e_refl = sp_fft.fft(sp_fft.ifftshift(spectrum * h_r_eff))

        self._transmission_signal = LaserSignal(t_grid.copy(), e_trans, central_wavelength=lambda0)
        self._reflection_signal = LaserSignal(t_grid.copy(), e_refl, central_wavelength=lambda0)
        self._frequency_grid = freqs
        self._transmission_response = t_power_resp
        self._reflection_response = r_power_resp
        self._resolved_params = {
            "frequency_bandwidth": d_nu,
            "wavelength_bandwidth": d_lambda,
            "relative_central_frequency": nu0p,
            "relative_central_wavelength": lambda0p,
        }

        return self._transmission_signal, self._reflection_signal

    def __call__(self, laser_signal: LaserSignal) -> Tuple[LaserSignal, LaserSignal]:
        return self.process(laser_signal)

    def plot(
        self,
        x_units: Literal["GHz", "THz", "nm", "pm"] = "GHz",
        show_transmission: bool = True,
        show_reflection: bool = False,
        ax: Optional[Axes] = None,
        xlim: Optional[Tuple[float, float]] = None,
    ) -> Axes:
        """Plot transmission and/or reflection power response (replaces `FilterMonitor`)."""
        import matplotlib.pyplot as plt

        if self._frequency_grid is None or self._resolved_params is None or self._transmission_signal is None:
            raise RuntimeError("Call the filter on a LaserSignal first before plotting.")

        if ax is None:
            _, ax = plt.subplots(figsize=(7.5, 4.0))

        freqs = self._frequency_grid
        lambda0 = self._transmission_signal.central_wavelength
        nu0p = self._resolved_params["relative_central_frequency"]
        lambda0p = self._resolved_params["relative_central_wavelength"]
        d_nu = self._resolved_params["frequency_bandwidth"]
        d_lambda = self._resolved_params["wavelength_bandwidth"]

        if x_units == "GHz":
            x_vals = freqs
            x_label = r"Frequency offset ($\nu - \nu_0$), GHz"
            center_line = nu0p
            auto_xlim = (nu0p - 2.0 * d_nu, nu0p + 2.0 * d_nu)
        elif x_units == "THz":
            x_vals = freqs * 1.0e-3
            x_label = r"Frequency offset ($\nu - \nu_0$), THz"
            center_line = nu0p * 1.0e-3
            auto_xlim = (1.0e-3 * (nu0p - 2.0 * d_nu), 1.0e-3 * (nu0p + 2.0 * d_nu))
        elif x_units == "nm":
            x_vals = -freqs * (lambda0 ** 2) / (SPEED_OF_LIGHT + freqs * lambda0)
            x_label = "Wavelength offset, nm"
            center_line = lambda0p
            auto_xlim = (lambda0p - 2.0 * d_lambda, lambda0p + 2.0 * d_lambda)
        elif x_units == "pm":
            x_vals = -1.0e3 * freqs * (lambda0 ** 2) / (SPEED_OF_LIGHT + freqs * lambda0)
            x_label = "Wavelength offset, pm"
            center_line = 1.0e3 * lambda0p
            auto_xlim = (1.0e3 * (lambda0p - 2.0 * d_lambda), 1.0e3 * (lambda0p + 2.0 * d_lambda))
        else:
            raise InvalidParameterError(
                f"Unknown x_units {x_units!r}. Allowed: 'GHz', 'THz', 'nm', 'pm'."
            )

        if show_transmission:
            ax.plot(x_vals, self._transmission_response, color=_COLOR_DARK_BLUE, lw=1.8, label="Transmission")
        if show_reflection:
            ax.plot(x_vals, self._reflection_response, color="black", linestyle="--", lw=1.8, label="Reflection")

        ax.axvline(center_line, color="gray", linestyle="--", lw=1.0)
        ax.set_xlabel(x_label)
        ax.set_ylabel("Power coefficient")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(xlim if xlim is not None else auto_xlim)
        if show_transmission and show_reflection:
            ax.legend()
        ax.grid(True, alpha=0.25)
        return ax

    def __repr__(self) -> str:
        return (
            f"OpticalBandpassFilter(freq_bw={self._freq_bw_spec}, wave_bw={self._wave_bw_spec}, "
            f"rel_freq={self._rel_freq_spec}, rel_wave={self._rel_wave_spec}, "
            f"phase_response={self.phase_response})"
        )
