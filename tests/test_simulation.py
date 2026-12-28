"""Unit tests for SimulationData container, export utilities, and plotting methods."""

import csv
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless test execution
import matplotlib.pyplot as plt
import numpy as np
import pytest

import simlad as sld
from simlad.exceptions import InvalidParameterError, SimladError


def _make_sample_simulation_data(with_temperature: bool = False) -> sld.SimulationData:
    """Create synthetic SimulationData for testing purposes."""
    t = np.linspace(0.0, 2.0, 201)  # dt = 0.01 ns
    carriers = 5.0e7 + 1.0e7 * np.sin(2.0 * np.pi * t)
    photons = 1.0e5 * (1.0 - np.exp(-t / 0.2))
    power = 2.0 * (1.0 - np.exp(-t / 0.2))  # mW
    phase = 8.0 * t  # exceeds 2*pi to verify wrapped vs unwrapped phase
    freq = 5.0 * np.cos(2.0 * np.pi * t)
    field = np.sqrt(power) * np.exp(-1j * phase)
    temp: Optional[np.ndarray] = 295.0 + 5.0 * (1.0 - np.exp(-t / 0.5)) if with_temperature else None

    return sld.SimulationData(
        time_grid=t,
        carrier_number=carriers,
        phase=phase,
        photon_number=photons,
        lasing_frequency=freq,
        complex_field=field,
        central_wavelength=1550.0,
        temperature=temp,
    )


def test_simulation_data_properties_and_validation() -> None:
    """Verify array properties, derived power/wrapped_phase, and shape validation."""
    sim = _make_sample_simulation_data(with_temperature=True)

    assert len(sim) == 201
    assert sim.dt == pytest.approx(0.01)
    assert sim.central_wavelength == 1550.0
    assert sim.has_temperature is True
    assert sim.temperature is not None

    np.testing.assert_allclose(sim.power, np.abs(sim.complex_field) ** 2)
    assert np.all(sim.wrapped_phase >= -np.pi) and np.all(sim.wrapped_phase <= np.pi)
    assert "has_temperature=True" in repr(sim)

    # Mismatched array lengths must raise InvalidParameterError
    t = np.linspace(0.0, 1.0, 10)
    with pytest.raises(InvalidParameterError):
        sld.SimulationData(
            time_grid=t,
            carrier_number=np.ones(9),
            phase=np.ones(10),
            photon_number=np.ones(10),
            lasing_frequency=np.ones(10),
            complex_field=np.ones(10, dtype=np.complex128),
        )


def test_simulation_data_to_laser_signal() -> None:
    """Verify conversion from SimulationData to an independent LaserSignal."""
    sim = _make_sample_simulation_data(with_temperature=False)
    sig = sim.to_laser_signal()

    assert isinstance(sig, sld.LaserSignal)
    assert sig.central_wavelength == sim.central_wavelength
    np.testing.assert_allclose(sig.time_grid, sim.time_grid)
    np.testing.assert_allclose(sig.complex_field, sim.complex_field)

    # Mutating converted signal must not mutate original SimulationData
    sig.complex_field = np.zeros_like(sig.complex_field)
    assert np.max(sim.power) > 0.0


def test_simulation_data_export_csv_and_dataframe(tmp_path: Path) -> None:
    """Verify CSV export (with Re/Im split and Temperature) and pandas DataFrame conversion."""
    sim_temp = _make_sample_simulation_data(with_temperature=True)
    csv_file = tmp_path / "sim_output.csv"

    saved_path = sim_temp.to_csv(csv_file)
    assert saved_path == csv_file
    assert csv_file.exists()

    with csv_file.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    assert rows[0] == [
        "XGrid",
        "CarrierNumber",
        "Phase",
        "PhotonNumber",
        "LasingFrequency",
        "ComplexFieldRe",
        "ComplexFieldIm",
        "Temperature",
    ]
    assert len(rows) == len(sim_temp) + 1  # header + 201 data rows

    # DataFrame export
    df = sim_temp.to_dataframe()
    assert len(df) == len(sim_temp)
    assert "temperature_K" in df.columns
    np.testing.assert_allclose(df["complex_field_re"].to_numpy(), np.real(sim_temp.complex_field))
    np.testing.assert_allclose(df["complex_field_im"].to_numpy(), np.imag(sim_temp.complex_field))


def test_simulation_data_plotting_methods() -> None:
    """Verify individual plot methods and multi-panel plot_all() execute cleanly."""
    laser = sld.Laser()
    sim_no_temp = _make_sample_simulation_data(with_temperature=False)
    sim_temp = _make_sample_simulation_data(with_temperature=True)

    # Individual plots
    ax_ph = sim_no_temp.plot_photons(xlim=(0.0, 1.5))
    assert ax_ph.get_ylabel() == "Photon number"
    assert ax_ph.get_xlim() == (0.0, 1.5)

    ax_car = sim_no_temp.plot_carriers(laser=laser)
    assert len(ax_car.lines) == 3  # N(t), N_th, N_0

    ax_phi = sim_no_temp.plot_phase(wrapped=True)
    assert ax_phi.get_ylabel() == "Phase, rad"

    ax_freq = sim_no_temp.plot_frequency()
    assert ax_freq.get_ylabel() == "Lasing frequency, GHz"

    # Temperature plotting errors & modes
    with pytest.raises(SimladError):
        sim_no_temp.plot_temperature()

    with pytest.raises(InvalidParameterError):
        sim_temp.plot_temperature(mode="difference", laser=None)

    ax_t_abs = sim_temp.plot_temperature(units="C", mode="absolute")
    assert ax_t_abs.get_ylabel() == "Temperature, °C"

    ax_t_diff = sim_temp.plot_temperature(laser=laser, units="K", mode="difference")
    assert "Delta T" in ax_t_diff.get_ylabel()

    # Multi-panel summaries
    fig4 = sim_no_temp.plot_all(laser=laser)
    assert len(fig4.axes) == 4

    fig5 = sim_temp.plot_all(laser=laser)
    assert len(fig5.axes) == 5

    plt.close("all")
