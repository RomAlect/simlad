"""Unit tests for Photodetector (and upcoming SpectrumAnalyzer)."""

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless test execution
import matplotlib.pyplot as plt
import numpy as np
import pytest

import simlad as sld
from simlad.exceptions import InvalidParameterError


def test_photodetector_unlimited_bandwidth_and_batch() -> None:
    """Verify ideal photodetector returns P(t) = |E(t)|^2 for single and batch inputs."""
    t = np.linspace(0.0, 2.0, 201)
    p1 = 3.0 * np.exp(-((t - 1.0) / 0.25) ** 2)
    p2 = np.full_like(t, 1.5)

    sig1 = sld.LaserSignal(t, np.sqrt(p1) * np.exp(-1j * 5.0 * t))
    sig2 = sld.LaserSignal(t, np.sqrt(p2) + 0.0j)

    pd = sld.Photodetector(frequency_bandwidth=np.inf)
    t_out, power_out = pd(sig1)

    np.testing.assert_allclose(t_out, t)
    np.testing.assert_allclose(power_out, p1)

    # Batch processing of a sequence of signals
    results = pd.detect([sig1, sig2])
    assert len(results) == 2
    np.testing.assert_allclose(results[0][1], p1)
    np.testing.assert_allclose(results[1][1], p2)


def test_photodetector_finite_bandwidth_attenuation() -> None:
    """Verify 2nd-order Bessel low-pass filtering attenuates high-frequency modulation."""
    t = np.arange(0.0, 10.0, 0.001)  # dt = 0.001 ns -> Fs = 1000 GHz, df = 0.1 GHz
    f_mod = 10.0  # 10 GHz sinusoidal intensity modulation
    p_dc = 2.0
    p_ac = 1.0
    p_in = p_dc + p_ac * np.cos(2.0 * np.pi * f_mod * t)
    sig = sld.LaserSignal(t, np.sqrt(p_in) + 0.0j)

    # Set detector bandwidth equal to modulation frequency (10 GHz -> -3 dB amplitude factor 1/sqrt(2))
    pd_10ghz = sld.Photodetector(frequency_bandwidth=10.0)
    _, p_10ghz = pd_10ghz(sig)

    assert np.mean(p_10ghz) == pytest.approx(p_dc, rel=1e-4)
    ac_amp_10ghz = 0.5 * (np.max(p_10ghz[1000:-1000]) - np.min(p_10ghz[1000:-1000]))
    assert ac_amp_10ghz == pytest.approx(p_ac / np.sqrt(2.0), rel=1e-3)

    # Narrowband detector (1 GHz) strongly suppresses 10 GHz modulation
    pd_1ghz = sld.Photodetector(frequency_bandwidth=1.0)
    _, p_1ghz = pd_1ghz(sig)
    ac_amp_1ghz = 0.5 * (np.max(p_1ghz[1000:-1000]) - np.min(p_1ghz[1000:-1000]))
    assert ac_amp_1ghz < 0.03 * p_ac


def test_photodetector_plotting_and_validation() -> None:
    """Verify Photodetector plotting and invalid parameter error handling."""
    t = np.linspace(0.0, 1.0, 101)
    sig1 = sld.LaserSignal(t, np.ones(101, dtype=np.complex128))
    sig2 = sld.LaserSignal(t, np.full(101, 2.0 + 0.0j))

    pd = sld.Photodetector(frequency_bandwidth=25.0)
    ax = pd.plot([sig1, sig2], labels=["Port 1", "Port 2"], xlim=(0.0, 0.8), ylim=(0.0, 5.0))
    assert len(ax.lines) == 2
    assert ax.get_xlim() == (0.0, 0.8)
    assert ax.get_ylim() == (0.0, 5.0)
    plt.close("all")

    with pytest.raises(InvalidParameterError):
        sld.Photodetector(frequency_bandwidth=0.0)
    with pytest.raises(InvalidParameterError):
        sld.Photodetector(frequency_bandwidth=-5.0)
    with pytest.raises(InvalidParameterError):
        sld.Photodetector(frequency_bandwidth=np.nan)
    with pytest.raises(InvalidParameterError):
        pd.detect([])
    with pytest.raises(InvalidParameterError):
        pd.plot([sig1, sig2], labels=["Only one label"])

def test_spectrum_analyzer_peak_detection_and_normalization() -> None:
    """Verify FFT frequency peak position, windowing, normalization, and wavelength units."""
    t = np.arange(0.0, 10.0, 0.002)  # dt = 0.002 ns -> Fs = 500 GHz, df = 0.1 GHz
    f_offset = 25.0  # +25 GHz optical frequency shift
    # E(t) = sqrt(P) * exp(-i * 2*pi*f_offset*t) -> peak at +25 GHz
    field = 2.0 * np.exp(-1j * 2.0 * np.pi * f_offset * t)
    sig = sld.LaserSignal(t, field, central_wavelength=1550.0)

    osa = sld.SpectrumAnalyzer(window="hann", normalization="peak", x_units="GHz")
    freqs, spec = osa(sig)

    assert np.max(spec) == pytest.approx(1.0)
    peak_freq = float(freqs[np.argmax(spec)])
    assert peak_freq == pytest.approx(f_offset, abs=0.1)

    # Integral normalization: sum(spec) * df_ghz == 1.0
    osa_int = sld.SpectrumAnalyzer(window="blackman", normalization="integral", x_units="THz")
    freqs_thz, spec_int = osa_int(sig)
    df_ghz = float(freqs_thz[1] - freqs_thz[0]) * 1.0e3
    assert np.sum(spec_int) * df_ghz == pytest.approx(1.0, rel=1e-5)

    # Wavelength units ('nm' and 'pm'): positive frequency offset -> negative wavelength offset
    osa_nm = sld.SpectrumAnalyzer(x_units="nm")
    waves_nm, spec_nm = osa_nm(sig)
    assert float(waves_nm[np.argmax(spec_nm)]) < 0.0

    # Batch spectrum comparison with different central wavelengths and plotting
    lambda2 = 1550.0 - 0.2  # Blue-shifted by ~+25 GHz
    sig2 = sld.LaserSignal(t, np.ones_like(field), central_wavelength=lambda2)
    x_batch, specs_batch = osa.analyze([sig, sig2])
    assert len(specs_batch) == 2

    ax = osa.plot([sig, sig2], labels=["Sig 1", "Sig 2"], log_scale=True, xlim=(-50.0, 50.0))
    assert len(ax.lines) == 2
    plt.close("all")

    with pytest.raises(InvalidParameterError):
        sld.SpectrumAnalyzer(window="kaiser")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        sld.SpectrumAnalyzer(normalization="rms")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        sld.SpectrumAnalyzer(x_units="Hz")  # type: ignore[arg-type]
