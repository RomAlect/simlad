"""simlad: Fast numerical simulation of semiconductor laser dynamics."""

from simlad.detection.photodetector import Photodetector
from simlad.detection.spectrum import SpectrumAnalyzer
from simlad.models.laser import Laser
from simlad.models.signals import LaserSignal, PumpSignal, Signal
from simlad.models.simulation import SimulationData
from simlad.optics.components import Beamsplitter, MZI, OpticalBandpassFilter
from simlad.optics.injection import OILBoundaries, cw_lasers_detuning, cw_lasers_power_ratio
from simlad.solvers.simulator import LDSimulation, LDSimulator, simulate
from simlad.exceptions import InvalidParameterError, SimladError
from simlad.sources.pump import (
    RandomPumpSignal,
    RegularPumpSignal,
    random_pump_signal,
    regular_pump_signal,
)

__version__ = "1.0.0"
__author__ = "Roman Shakhovoy"
__email__ = "r.shakhovoy@goqrate.com"

__all__ = [
    "InvalidParameterError",
    "SimladError",
    "Laser",
    "Signal",
    "PumpSignal",
    "LaserSignal",
    "SimulationData",
    "regular_pump_signal",
    "random_pump_signal",
    "RegularPumpSignal",
    "RandomPumpSignal",
    "LDSimulator",
    "simulate",
    "LDSimulation",
    "Beamsplitter",
    "MZI",
    "OpticalBandpassFilter",
    "OILBoundaries",
    "cw_lasers_detuning",
    "cw_lasers_power_ratio",
    "Photodetector",
    "SpectrumAnalyzer",
]
