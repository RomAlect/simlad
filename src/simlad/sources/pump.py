"""Pump current signal generators (periodic pulse trains and random digital streams)."""

from __future__ import annotations

from typing import Literal, Optional, Sequence, Union

import numpy as np
from scipy import signal as sp_signal

from simlad.exceptions import InvalidParameterError
from simlad.models.signals import PumpSignal

FilterType = Optional[Literal["bessel", "butterworth", "chebyshev1", "chebyshev2"]]


def _validate_pump_common(
    period: float,
    pulse_width: float,
    pulse_rise_fall_time: float,
    t_max: float,
    dt: float,
    filter_name: FilterType,
    filter_order: int,
    cutoff_frequency: float,
) -> Optional[str]:
    """Validate common parameters for pump signal generators."""
    if period <= 0.0:
        raise InvalidParameterError(f"period must be > 0, got {period}.")
    if pulse_width <= 0.0:
        raise InvalidParameterError(f"pulse_width must be > 0, got {pulse_width}.")
    if pulse_width > period:
        raise InvalidParameterError(
            f"pulse_width ({pulse_width} ns) must not exceed period ({period} ns)."
        )
    if pulse_rise_fall_time <= 0.0:
        raise InvalidParameterError(
            f"pulse_rise_fall_time must be > 0, got {pulse_rise_fall_time}."
        )
    if t_max <= 0.0:
        raise InvalidParameterError(f"t_max must be > 0, got {t_max}.")
    if dt <= 0.0 or dt >= t_max:
        raise InvalidParameterError(f"dt ({dt} ns) must be in (0, t_max).")
    if cutoff_frequency <= 0.0:
        raise InvalidParameterError(f"cutoff_frequency must be > 0, got {cutoff_frequency}.")
    if isinstance(filter_order, bool) or not isinstance(filter_order, int) or filter_order < 1:
        raise InvalidParameterError(
            f"filter_order must be a positive integer, got {filter_order!r}."
        )

    if filter_name is None:
        return None
    normalized_filter = filter_name.lower()
    allowed = {"bessel", "butterworth", "chebyshev1", "chebyshev2"}
    if normalized_filter not in allowed:
        raise InvalidParameterError(
            f"Unknown filter_name {filter_name!r}. Allowed: None, {sorted(allowed)}."
        )
    return normalized_filter


def _apply_lowpass_filter(
    waveform: np.ndarray,
    dt: float,
    filter_name: Optional[str],
    filter_order: int,
    cutoff_frequency: float,
) -> np.ndarray:
    """Apply a causal digital IIR lowpass filter using second-order sections (SOS)."""
    if filter_name is None:
        return waveform

    fs = 1.0 / dt  # Sampling frequency in GHz (since dt is in ns)
    nyquist = 0.5 * fs
    if cutoff_frequency >= nyquist:
        raise InvalidParameterError(
            f"cutoff_frequency ({cutoff_frequency} GHz) must be less than Nyquist frequency "
            f"({nyquist:.3f} GHz for dt={dt} ns)."
        )

    wn = cutoff_frequency / nyquist  # Normalized cutoff in (0, 1)

    if filter_name == "bessel":
        sos = sp_signal.bessel(filter_order, wn, btype="low", norm="mag", output="sos")
    elif filter_name == "butterworth":
        sos = sp_signal.butter(filter_order, wn, btype="low", output="sos")
    elif filter_name == "chebyshev1":
        # 0.5 dB passband ripple matches Mathematica Chebyshev1FilterModel default
        sos = sp_signal.cheby1(filter_order, 0.5, wn, btype="low", output="sos")
    elif filter_name == "chebyshev2":
        # 40 dB stopband attenuation matches Mathematica Chebyshev2FilterModel default
        sos = sp_signal.cheby2(filter_order, 40.0, wn, btype="low", output="sos")
    else:
        raise InvalidParameterError(f"Unsupported filter_name: {filter_name}")

    return sp_signal.sosfilt(sos, waveform)


def _single_pulse_shape(t_rel: np.ndarray, width: float, tau_rc: float) -> np.ndarray:
    """Vectorized RC-shaped pulse starting at t_rel = 0 with duration `width`."""
    out = np.zeros_like(t_rel, dtype=np.float64)
    active = t_rel >= 0.0
    t_act = t_rel[active]

    rise = 1.0 - np.exp(-t_act / tau_rc)
    fall = np.where(t_act > width, np.exp(-(t_act - width) / tau_rc), 1.0)
    out[active] = rise * fall
    return out


def regular_pump_signal(
    period: float = 1.0,                     # ns
    pulse_width: float = 0.5,                # ns
    pulse_rise_fall_time: float = 0.01,      # ns
    time_shift: float = 0.0,                 # ns
    t_max: float = 1.0,                      # ns
    dt: float = 0.001,                       # ns
    filter_name: FilterType = None,
    filter_order: int = 2,
    cutoff_frequency: float = 1.0,           # GHz
    bias_current: float = 5.0,               # mA
    peak_to_peak_current: float = 15.0,      # mA
) -> PumpSignal:
    """Generate a periodic pulse-train pump current signal I(t) in mA."""
    norm_filter = _validate_pump_common(
        period, pulse_width, pulse_rise_fall_time, t_max, dt,
        filter_name, filter_order, cutoff_frequency,
    )

    total_duration = t_max + max(0.0, time_shift)
    n_pts = max(2, int(np.round(total_duration / dt)))
    t_grid = np.arange(n_pts, dtype=np.float64) * dt

    t_shifted = t_grid - time_shift
    envelope = np.zeros_like(t_grid, dtype=np.float64)

    # Inside active window [time_shift, time_shift + t_max]
    in_window = (t_shifted >= 0.0) & (t_shifted <= t_max)
    t_win = t_shifted[in_window]
    t_mod = np.mod(t_win, period)

    rise = 1.0 - np.exp(-t_mod / pulse_rise_fall_time)
    fall = np.where(t_mod > pulse_width, np.exp(-(t_mod - pulse_width) / pulse_rise_fall_time), 1.0)
    envelope[in_window] = rise * fall

    # Exponential tail after t_max + time_shift (matching RegularPumpSignal in LaserDynamica.m)
    after_window = t_shifted > t_max
    if np.any(after_window):
        t_end_mod = np.mod(t_max, period)
        end_val = (1.0 - np.exp(-t_end_mod / pulse_rise_fall_time)) * (
            np.exp(-(t_end_mod - pulse_width) / pulse_rise_fall_time) if t_end_mod > pulse_width else 1.0
        )
        envelope[after_window] = end_val * np.exp(-(t_shifted[after_window] - t_max) / pulse_rise_fall_time)

    filtered_env = _apply_lowpass_filter(
        envelope, dt, norm_filter, filter_order, cutoff_frequency
    )
    current = bias_current + peak_to_peak_current * filtered_env
    return PumpSignal(time_grid=t_grid, current=current)


def random_pump_signal(
    period: float = 1.0,                                 # ns
    pulse_width: float = 0.5,                            # ns
    pulse_rise_fall_time: float = 0.01,                  # ns
    time_shift: float = 0.0,                             # ns
    t_max: float = 10.0,                                 # ns
    dt: float = 0.001,                                   # ns
    filter_name: FilterType = None,
    filter_order: int = 2,
    cutoff_frequency: float = 1.0,                       # GHz
    bias_current: float = 5.0,                           # mA
    peak_to_peak_current: float = 15.0,                  # mA
    random_bit_string: Optional[Union[str, Sequence[int]]] = None,
    seed: Optional[int] = None,
) -> PumpSignal:
    """Generate a pseudo-random NRZ/RZ digital pulse-train pump signal I(t) in mA."""
    norm_filter = _validate_pump_common(
        period, pulse_width, pulse_rise_fall_time, t_max, dt,
        filter_name, filter_order, cutoff_frequency,
    )

    if random_bit_string is None:
        n_bits = max(1, int(np.floor(t_max / period)))
        rng = np.random.default_rng(seed)
        bits = rng.integers(0, 2, size=n_bits)
    elif isinstance(random_bit_string, str):
        if len(random_bit_string) == 0 or set(random_bit_string) - {"0", "1"}:
            raise InvalidParameterError(
                "random_bit_string must be a non-empty string containing only '0' and '1'."
            )
        bits = np.array([int(ch) for ch in random_bit_string], dtype=np.int64)
    else:
        bits = np.asarray(random_bit_string, dtype=np.int64)
        if bits.ndim != 1 or bits.size == 0 or not np.all((bits == 0) | (bits == 1)):
            raise InvalidParameterError(
                "random_bit_string sequence must contain only 0 and 1."
            )

    # Append trailing zero bit for clean pulse falloff, matching LaserDynamica.m
    bits_padded = np.append(bits, 0)
    t_max_eff = max(t_max, bits_padded.size * period)
    total_duration = t_max_eff + max(0.0, time_shift)

    n_pts = max(2, int(np.round(total_duration / dt)))
    t_grid = np.arange(n_pts, dtype=np.float64) * dt
    t_shifted = t_grid - time_shift

    envelope = np.zeros_like(t_grid, dtype=np.float64)
    for idx, bit in enumerate(bits_padded):
        if bit == 1:
            envelope += _single_pulse_shape(t_shifted - idx * period, pulse_width, pulse_rise_fall_time)

    filtered_env = _apply_lowpass_filter(
        envelope, dt, norm_filter, filter_order, cutoff_frequency
    )
    current = bias_current + peak_to_peak_current * filtered_env
    return PumpSignal(time_grid=t_grid, current=current)


# Aliases in PascalCase for users transitioning from LaserDynamica (Mathematica)
RegularPumpSignal = regular_pump_signal
RandomPumpSignal = random_pump_signal