"""Photodetector model converting complex optical fields into electrical power traces."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple, Union, overload

import numpy as np
from scipy import fft as sp_fft

from simlad.exceptions import InvalidParameterError
from simlad.models.signals import LaserSignal

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_COLOR_DARK_BLUE = "#004f9f"


class Photodetector:
    """Optical photodetector converting `LaserSignal` complex fields into power (mW).

    When `frequency_bandwidth` is finite (in GHz), applies a 2nd-order Bessel
    low-pass filter in the frequency domain. Setting `phase_response=True` (default)
    uses the full complex causal transfer function (introducing physical Bessel group delay),
    while `phase_response=False` uses zero-phase amplitude filtering (`|H(f)|`).
    """

    def __init__(
        self,
        frequency_bandwidth: float = np.inf,
        phase_response: bool = True,
    ) -> None:
        self.frequency_bandwidth = frequency_bandwidth
        self.phase_response = phase_response

    @property
    def frequency_bandwidth(self) -> float:
        """3-dB electrical bandwidth in GHz (`np.inf` for ideal unlimited bandwidth)."""
        return self._frequency_bandwidth

    @frequency_bandwidth.setter
    def frequency_bandwidth(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidParameterError(
                f"frequency_bandwidth must be a positive number or np.inf, got {value!r}."
            )
        val = float(value)
        if math.isnan(val) or val <= 0.0:
            raise InvalidParameterError(
                f"frequency_bandwidth must be > 0 or np.inf, got {value!r}."
            )
        self._frequency_bandwidth = val

    @property
    def phase_response(self) -> bool:
        """Whether to apply the causal complex phase response (`True`) or zero-phase (`False`)."""
        return self._phase_response

    @phase_response.setter
    def phase_response(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise InvalidParameterError(f"phase_response must be a bool, got {value!r}.")
        self._phase_response = value

    @staticmethod
    def _bessel2_transfer_function(freqs: np.ndarray, bandwidth: float) -> np.ndarray:
        """Complex transfer function H(f) of a 2nd-order low-pass Bessel filter (-3 dB at `bandwidth`)."""
        # Standard 2nd-order Bessel H(s) = 3 / (s^2 + 3*s + 3) has -3 dB cutoff at w0 = 1.3616541287161306
        # For numpy/scipy standard fft (exp(-i*2*pi*f*t)), causal Laplace variable is s = +i * w
        s = 1j * (freqs / bandwidth) * 1.3616541287161306
        return 3.0 / (s * s + 3.0 * s + 3.0)

    def _detect_single(self, laser_signal: LaserSignal) -> Tuple[np.ndarray, np.ndarray]:
        if not isinstance(laser_signal, LaserSignal):
            raise InvalidParameterError(
                f"Expected a LaserSignal instance, got {type(laser_signal).__name__}."
            )

        t_grid = laser_signal.time_grid.copy()
        p_vals = laser_signal.power

        if math.isinf(self._frequency_bandwidth):
            return t_grid, p_vals

        dt = laser_signal.dt
        n_pts = len(laser_signal)
        freqs = sp_fft.fftshift(sp_fft.fftfreq(n_pts, d=dt))  # GHz
        fft_p = sp_fft.fftshift(sp_fft.fft(p_vals))

        h_transfer = self._bessel2_transfer_function(freqs, self._frequency_bandwidth)
        h_eff = h_transfer if self._phase_response else np.abs(h_transfer)

        p_filtered = np.real(sp_fft.ifft(sp_fft.ifftshift(fft_p * h_eff)))
        return t_grid, p_filtered

    @overload
    def detect(self, signals: LaserSignal) -> Tuple[np.ndarray, np.ndarray]: ...

    @overload
    def detect(
        self, signals: Sequence[LaserSignal]
    ) -> List[Tuple[np.ndarray, np.ndarray]]: ...

    def detect(
        self, signals: Union[LaserSignal, Sequence[LaserSignal]]
    ) -> Union[Tuple[np.ndarray, np.ndarray], List[Tuple[np.ndarray, np.ndarray]]]:
        """Compute `(time_grid, power_mW)` for a single `LaserSignal` or a sequence of signals."""
        if isinstance(signals, LaserSignal):
            return self._detect_single(signals)
        if isinstance(signals, Sequence) and not isinstance(signals, (str, bytes)):
            if len(signals) == 0:
                raise InvalidParameterError("signals sequence must not be empty.")
            return [self._detect_single(sig) for sig in signals]
        raise InvalidParameterError(
            f"Expected a LaserSignal or sequence of LaserSignals, got {type(signals).__name__}."
        )

    def __call__(
        self, signals: Union[LaserSignal, Sequence[LaserSignal]]
    ) -> Union[Tuple[np.ndarray, np.ndarray], List[Tuple[np.ndarray, np.ndarray]]]:
        return self.detect(signals)

    def plot(
        self,
        signals: Union[LaserSignal, Sequence[LaserSignal]],
        labels: Optional[Sequence[str]] = None,
        ax: Optional[Axes] = None,
        xlim: Optional[Tuple[float, float]] = None,
        ylim: Optional[Tuple[float, float]] = None,
    ) -> Axes:
        """Plot detected optical power (mW) versus time for one or more signals."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7.5, 4.0))

        sig_list = [signals] if isinstance(signals, LaserSignal) else list(signals)
        traces = [self._detect_single(s) for s in sig_list]

        if labels is not None and len(labels) != len(traces):
            raise InvalidParameterError(
                f"Number of labels ({len(labels)}) must match number of signals ({len(traces)})."
            )

        for idx, (t_grid, p_vals) in enumerate(traces):
            lbl = labels[idx] if labels is not None else f"Signal {idx + 1}"
            color = _COLOR_DARK_BLUE if len(traces) == 1 else None
            ax.plot(t_grid, p_vals, lw=1.5, color=color, label=lbl)

        ax.set_xlabel("Time, ns")
        ax.set_ylabel("Optical power, mW")
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        if len(traces) > 1 or labels is not None:
            ax.legend()
        ax.grid(True, alpha=0.25)
        return ax

    def __repr__(self) -> str:
        return f"Photodetector(frequency_bandwidth={self._frequency_bandwidth})"
