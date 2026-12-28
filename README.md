# `simlad` — Simulation of Semiconductor Laser Dynamics

[![PyPI version](https://img.shields.io/pypi/v/simlad.svg)](https://pypi.org/project/simlad/1.0.0/)
[![Python versions](https://img.shields.io/pypi/pyversions/simlad.svg)](https://pypi.org/project/simlad/1.0.0/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)


**`simlad`** is a high-performance, object-oriented Python library for numerical simulation of single-mode semiconductor laser dynamics. Built on top of NumPy, SciPy, and Numba, it integrates deterministic and stochastic rate equations at C-like speed and provides modular models for electrical pump drivers, passive optical components, optical injection locking, and detection systems.

`simlad` is the Python successor to the `LaserDynamica` package originally developed for Wolfram Mathematica.

---

## Key Features
git add README.md pyproject.toml
- **Numba-Compiled ODE & SDE Rate Equation Solvers:**
  - Deterministic integration via Explicit Euler (`"euler"`) and 4th-order Runge–Kutta (`"rk4"`).
  - Stochastic integration with 3-channel Langevin spontaneous emission and carrier noise via Euler–Maruyama (`"euler_maruyama"`) and Platen's Stochastic Runge–Kutta (`"srk"`).
- **Comprehensive Laser Physics:**
  - Nonlinear gain compression, linewidth enhancement (α-factor), active-region self-heating, and thermal frequency chirp.
  - External optical injection locking (OIL) with arbitrary master laser fields and frequency detunings.
- **Electrical Pump Signal Generators:**
  - Periodic pulse trains (`regular_pump_signal`) and pseudo-random NRZ/RZ bit streams (`random_pump_signal`) with causal Bessel, Butterworth, and Chebyshev low-pass filtering.
- **Optical Injection Stability Analysis:**
  - Steady-state detuning (`cw_lasers_detuning`), master-to-slave power ratio (`cw_lasers_power_ratio`), and 2D saddle-node / Hopf stability boundary extraction (`OILBoundaries`).
- **Passive Optical Components & Detection:**
  - Lossless two-port `Beamsplitter`, asymmetric Mach–Zehnder interferometer (`MZI`), 4th-order Butterworth `OpticalBandpassFilter`, causal Bessel `Photodetector`, and zero-padded `SpectrumAnalyzer`.

---

## Installation

### From PyPI (recommended)

```bash
pip install simlad
```

### From Source (for development)

```bash
git clone https://github.com/RomAlect/simlad.git
cd simlad
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

---

## Quickstart

Below is a minimal example simulating gain-switched pulses of a semiconductor laser with Langevin noise, followed by photodetection and spectral analysis:

```python
import matplotlib.pyplot as plt
import simlad as sld

# 1. Initialize a semiconductor laser with validated mutable properties
laser = sld.Laser(
    threshold_current=10.0,
    transparency_current=9.0,
    spontaneous_emission_factor=1.0e-5,
    henry_factor=5.0,
)

# 2. Generate a 1 GHz periodic pump pulse train (4 pulses over 4 ns)
pump = sld.regular_pump_signal(
    period=1.0,                 # ns
    pulse_width=0.3,            # ns
    pulse_rise_fall_time=0.015, # ns
    t_max=4.0,                  # ns
    dt=0.0005,                  # ns
    bias_current=8.0,           # mA
    peak_to_peak_current=22.0,  # mA
    filter_name="bessel",
    filter_order=2,
    cutoff_frequency=10.0,      # GHz
)

# 3. Run stochastic rate equation simulation
sim_data = sld.simulate(
    laser=laser,
    pump_signal=pump,
    dt=0.0005,
    stochastics=True,
    stochastic_method="srk",
    seed=42,
)

# 4. Plot photon number, carrier density, optical phase, and frequency chirp
sim_data.plot_all(laser=laser)
plt.show()

# 5. Detect with a 10 GHz photodetector and inspect the zero-padded spectrum
optical_sig = sim_data.to_laser_signal()
pd = sld.Photodetector(frequency_bandwidth=10.0)
osa = sld.SpectrumAnalyzer(window=None, normalization="peak", x_units="GHz", zero_padding_factor=8)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
pd.plot(optical_sig, ax=ax1)
osa.plot(optical_sig.cut(t_min=2.0, t_max=3.0), log_scale=True, ax=ax2, xlim=(-40.0, 60.0), ylim=(-50.0, 5.0))
plt.tight_layout()
plt.show()
```

For a complete interactive walkthrough covering thermal effects, two-laser interference, Mach–Zehnder interferometers, bandpass filtering, and optical injection locking diagrams, see [`examples/quickstart.ipynb`](examples/quickstart.ipynb).

---

## Package Overview

| Module | Main Classes & Functions | Description |
| :--- | :--- | :--- |
| `simlad.models` | `Laser`, `PumpSignal`, `LaserSignal`, `SimulationData` | Validated physical parameter containers, time-domain signal arithmetic (`+`, `*`, `.cut()`), CSV/DataFrame export, and quick plotting. |
| `simlad.sources` | `regular_pump_signal`, `random_pump_signal` | Vectorized periodic and pseudo-random digital pump current generators with IIR low-pass filtering. |
| `simlad.solvers` | `LDSimulator`, `simulate` | High-level simulator interface wrapping Numba-compiled deterministic and stochastic rate equation integrators. |
| `simlad.optics` | `Beamsplitter`, `MZI`, `OpticalBandpassFilter`, `OILBoundaries`, `cw_lasers_detuning`, `cw_lasers_power_ratio` | Passive optical components and steady-state / bifurcation boundary calculators for optical injection locking. |
| `simlad.detection` | `Photodetector`, `SpectrumAnalyzer` | Causal Bessel-filtered photodetector and windowed/zero-padded FFT optical spectrum analyzer. |

---

## Physical Units & Conventions

All quantities in `simlad` follow consistent physical units tailored to ultrafast semiconductor laser dynamics:

- **Time (`t`, `dt`, lifetimes, delays):** nanoseconds ($\text{ns}$)
- **Frequency & Bandwidth ($\Delta\nu$, $B$, $k_{\text{inj}}$):** gigahertz ($\text{GHz}$)
- **Wavelength ($\lambda_0$, $\Delta\lambda$):** nanometers ($\text{nm}$)
- **Electric Current ($I$, $I_{\text{th}}$, $I_0$):** milliamperes ($\text{mA}$)
- **Optical Power ($P$) & Complex Field ($E$):** milliwatts ($\text{mW}$) and $\sqrt{\text{mW}}$, with $E(t) = \sqrt{P(t)} e^{-i\phi(t)}$
- **Temperature ($T$, $T_c$):** kelvins ($\text{K}$)
- **Time Grids:** Half-open intervals $[0, t_{\max})$ generated via `np.arange(0.0, t_max, dt)`

---

## Citation

If you use `simlad` in academic research, please cite:

```bibtex
@software{shakhovoy_simlad_2026,
  author       = {Shakhovoy, Roman},
  title        = {simlad: Simulation of Semiconductor Laser Dynamics in Python},
  year         = {2026},
  version      = {1.0.0},
  url          = {https://github.com/RomAlect/simlad}
}
```

---

## Author & License

- **Author:** Roman Shakhovoy ([r.shakhovoy@goqrate.com](mailto:r.shakhovoy@goqrate.com))
- **License:** Distributed under the [MIT License](LICENSE).