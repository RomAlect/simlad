"""Optical spectrum analyzer using windowed FFT."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Literal, Optional, Sequence, Tuple, Union, overload

import numpy as np
from scipy import fft as sp_fft
from scipy.signal import windows as sp_windows

from simlad.constants import SPEED_OF_LIGHT
from simlad.exceptions import InvalidParameterError
from simlad.models.signals import LaserSignal

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_COLOR_DARK_BLUE = "#004f9f"

WindowType = Optional[Literal["hann", "hamming", "blackman"]]
NormalizationType = Optional[Literal["peak", "integral"]]
SpectrumXUnits = Literal["GHz", "THz", "nm", "pm"]


class SpectrumAnalyzer:
    """Optical spectrum analyzer computing power spectral density via windowed FFT."""

    def __init__(
        self,
        window: WindowType = None,
        normalization: NormalizationType = "peak",
        x_units: SpectrumXUnits = "GHz",
        zero_padding_factor: int = 1,
    ) -> None:
        self.window = window
        self.normalization = normalization
        self.x_units = x_units
        self.zero_padding_factor = zero_padding_factor

    @property
    def zero_padding_factor(self) -> int:
        """Integer zero-padding multiplier (>= 1) for frequency-grid interpolation."""
        return self._zero_padding_factor

    @zero_padding_factor.setter
    def zero_padding_factor(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise InvalidParameterError(
                f"zero_padding_factor must be an integer >= 1, got {value!r}."
            )
        self._zero_padding_factor = value


    @property
    def window(self) -> WindowType:
        """Apodization window applied prior to FFT (None, 'hann', 'hamming', or 'blackman')."""
        return self._window

    @window.setter
    def window(self, value: WindowType) -> None:
        if value is None:
            self._window = None
            return
        val = value.lower().strip()
        if val not in ("hann", "hamming", "blackman"):
            raise InvalidParameterError(
                f"Unknown window {value!r}. Allowed: None, 'hann', 'hamming', 'blackman'."
            )
        self._window = val  # type: ignore[assignment]

    @property
    def normalization(self) -> NormalizationType:
        """Spectrum normalization mode ('peak', 'integral', or None)."""
        return self._normalization

    @normalization.setter
    def normalization(self, value: NormalizationType) -> None:
        if value is None:
            self._normalization = None
            return
        val = value.lower().strip()
        if val not in ("peak", "integral"):
            raise InvalidParameterError(
                f"Unknown normalization {value!r}. Allowed: 'peak', 'integral', or None."
            )
        self._normalization = val  # type: ignore[assignment]

    @property
    def x_units(self) -> SpectrumXUnits:
        """Horizontal axis units ('GHz', 'THz', 'nm', or 'pm')."""
        return self._x_units

    @x_units.setter
    def x_units(self, value: SpectrumXUnits) -> None:
        if value not in ("GHz", "THz", "nm", "pm"):
            raise InvalidParameterError(
                f"Unknown x_units {value!r}. Allowed: 'GHz', 'THz', 'nm', 'pm'."
            )
        self._x_units = value

    def _build_window(self, n_pts: int) -> np.ndarray:
        if self._window == "hann":
            return sp_windows.hann(n_pts, sym=True)
        if self._window == "hamming":
            return sp_windows.hamming(n_pts, sym=True)
        if self._window == "blackman":
            return sp_windows.blackman(n_pts, sym=True)
        return np.ones(n_pts, dtype=np.float64)

    def _convert_x_axis(self, freqs_ghz: np.ndarray, lambda0_nm: float) -> np.ndarray:
        if self._x_units == "GHz":
            return freqs_ghz
        if self._x_units == "THz":
            return freqs_ghz * 1.0e-3
        if self._x_units == "nm":
            return -freqs_ghz * (lambda0_nm ** 2) / (SPEED_OF_LIGHT + freqs_ghz * lambda0_nm)
        # "pm"
        return -1.0e3 * freqs_ghz * (lambda0_nm ** 2) / (SPEED_OF_LIGHT + freqs_ghz * lambda0_nm)

    def _compute_single(
        self, laser_signal: LaserSignal, lambda_ref: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not isinstance(laser_signal, LaserSignal):
            raise InvalidParameterError(
                f"Expected a LaserSignal instance, got {type(laser_signal).__name__}."
            )

        t_grid = laser_signal.time_grid
        e_vals = laser_signal.complex_field
        lambda_sig = laser_signal.central_wavelength

        if lambda_sig != lambda_ref:
            df = SPEED_OF_LIGHT / lambda_sig - SPEED_OF_LIGHT / lambda_ref
            e_vals = e_vals * np.exp(-1j * 2.0 * np.pi * df * t_grid)

        dt = laser_signal.dt
        n_pts = len(laser_signal)
        win = self._build_window(n_pts)
        windowed = e_vals * win

        # Use ifft (positive exponent +i*2*pi*f*t) so E(t) = sqrt(P)*exp(-i*2*pi*df*t) maps to +df,
        # matching Wolfram Mathematica's Fourier convention
        n_fft = n_pts * self._zero_padding_factor
        spectrum = np.abs(sp_fft.fftshift(sp_fft.ifft(windowed, n=n_fft))) ** 2
        freqs = sp_fft.fftshift(sp_fft.fftfreq(n_fft, d=dt))  # GHz


        if self._normalization == "peak":
            peak_val = float(np.max(spectrum))
            if peak_val > 0.0:
                spectrum = spectrum / peak_val
        elif self._normalization == "integral":
            df_step = float(freqs[1] - freqs[0])
            integral_val = float(np.sum(spectrum) * df_step)
            if integral_val > 0.0:
                spectrum = spectrum / integral_val

        x_vals = self._convert_x_axis(freqs, lambda_ref)
        return x_vals, spectrum

    @overload
    def analyze(self, signals: LaserSignal) -> Tuple[np.ndarray, np.ndarray]: ...

    @overload
    def analyze(
        self, signals: Sequence[LaserSignal]
    ) -> Tuple[np.ndarray, List[np.ndarray]]: ...

    def analyze(
        self, signals: Union[LaserSignal, Sequence[LaserSignal]]
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, List[np.ndarray]]]:
        """Compute `(x_axis, spectrum)` for one signal or `(x_axis, [spec1, ...])` for a sequence."""
        if isinstance(signals, LaserSignal):
            return self._compute_single(signals, signals.central_wavelength)

        if isinstance(signals, Sequence) and not isinstance(signals, (str, bytes)):
            if len(signals) == 0:
                raise InvalidParameterError("signals sequence must not be empty.")
            first = signals[0]
            if not isinstance(first, LaserSignal):
                raise InvalidParameterError(
                    f"Expected LaserSignal elements, got {type(first).__name__}."
                )
            lambda_ref = first.central_wavelength
            x_ref, spec_first = self._compute_single(first, lambda_ref)
            spectra_list: List[np.ndarray] = [spec_first]

            for sig in signals[1:]:
                x_cur, spec_cur = self._compute_single(sig, lambda_ref)
                if not np.array_equal(x_cur, x_ref):
                    # Ensure ascending x-order for np.interp (wavelength axes run descending)
                    if x_cur[0] > x_cur[-1]:
                        spec_cur = np.interp(x_ref[::-1], x_cur[::-1], spec_cur[::-1])[::-1]
                    else:
                        spec_cur = np.interp(x_ref, x_cur, spec_cur)
                spectra_list.append(spec_cur)

            return x_ref, spectra_list

        raise InvalidParameterError(
            f"Expected a LaserSignal or sequence of LaserSignals, got {type(signals).__name__}."
        )

    def __call__(
        self, signals: Union[LaserSignal, Sequence[LaserSignal]]
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, List[np.ndarray]]]:
        return self.analyze(signals)

    def plot(
        self,
        signals: Union[LaserSignal, Sequence[LaserSignal]],
        labels: Optional[Sequence[str]] = None,
        log_scale: bool = False,
        ax: Optional[Axes] = None,
        xlim: Optional[Tuple[float, float]] = (-100.0, 100.0),
        ylim: Optional[Tuple[float, float]] = None,
    ) -> Axes:
        """Plot optical power spectrum in linear or dB (`log_scale=True`) units."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7.5, 4.0))

        if isinstance(signals, LaserSignal):
            lambda_ref = signals.central_wavelength
            x_vals, spec = self.analyze(signals)
            spectra = [spec]
        else:
            if len(signals) == 0:
                raise InvalidParameterError("signals sequence must not be empty.")
            lambda_ref = signals[0].central_wavelength
            x_vals, spectra = self.analyze(signals)

        if labels is not None and len(labels) != len(spectra):
            raise InvalidParameterError(
                f"Number of labels ({len(labels)}) must match number of signals ({len(spectra)})."
            )

        for idx, spec in enumerate(spectra):
            y_vals = 10.0 * np.log10(np.maximum(spec, 1.0e-30)) if log_scale else spec
            lbl = labels[idx] if labels is not None else f"Spectrum {idx + 1}"
            color = _COLOR_DARK_BLUE if len(spectra) == 1 else None
            ax.plot(x_vals, y_vals, lw=1.4, color=color, label=lbl)

        nu0_thz = SPEED_OF_LIGHT / lambda_ref * 1.0e-3
        if self._x_units in ("GHz", "THz"):
            x_label = rf"Frequency offset ($\nu - \nu_0$), {self._x_units}"
            ref_text = rf"$\nu_0 = {nu0_thz:.3f}$ THz"
        else:
            x_label = f"Wavelength offset, {self._x_units}"
            ref_text = rf"$\lambda_0 = {lambda_ref:.3f}$ nm"

        ax.text(
            0.97,
            0.94,
            ref_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8, edgecolor="none"),
        )

        ax.set_xlabel(x_label)
        ax.set_ylabel("Spectral power, dB" if log_scale else "Spectral power, arb. units")
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        if len(spectra) > 1 or labels is not None:
            ax.legend(loc="upper left")
        ax.grid(True, alpha=0.25)
        return ax

    def __repr__(self) -> str:
        return (
            f"SpectrumAnalyzer(window={self._window!r}, "
            f"normalization={self._normalization!r}, x_units={self._x_units!r})"
        )
