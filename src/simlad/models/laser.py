"""Semiconductor laser model definition."""

from typing import Any, Dict

from simlad.constants import ELEMENTARY_CHARGE, SPEED_OF_LIGHT
from simlad.exceptions import InvalidParameterError


def _validate_real(name: str, value: Any) -> float:
    """Ensure value is a real number (not bool) and return it as float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidParameterError(
            f"Parameter '{name}' must be a real number, got {type(value).__name__}."
        )
    return float(value)


def _validate_positive(name: str, value: Any) -> float:
    """Ensure value is strictly positive (> 0)."""
    val = _validate_real(name, value)
    if val <= 0.0:
        raise InvalidParameterError(f"Parameter '{name}' must be > 0, got {val}.")
    return val


def _validate_non_negative(name: str, value: Any) -> float:
    """Ensure value is non-negative (>= 0)."""
    val = _validate_real(name, value)
    if val < 0.0:
        raise InvalidParameterError(f"Parameter '{name}' must be >= 0, got {val}.")
    return val


def _validate_unit_interval(name: str, value: Any, strict_positive: bool = False) -> float:
    """Ensure value lies in [0, 1] or (0, 1]."""
    val = _validate_positive(name, value) if strict_positive else _validate_non_negative(name, value)
    if val > 1.0:
        raise InvalidParameterError(f"Parameter '{name}' must be <= 1.0, got {val}.")
    return val


_PARAM_UNITS: Dict[str, str] = {
    "threshold_current": "mA",
    "transparency_current": "mA",
    "confinement_factor": "dimensionless",
    "carrier_lifetime": "ns",
    "photon_lifetime": "ns",
    "spontaneous_emission_factor": "dimensionless",
    "gain_compression_factor": "1/W",
    "henry_factor": "dimensionless",
    "initial_photon_number": "dimensionless",
    "initial_phase": "rad",
    "initial_carrier_number": "dimensionless",
    "central_wavelength": "nm",
    "extraction_efficiency": "dimensionless",
    "internal_quantum_efficiency": "dimensionless",
    "temperature_rise_time": "ns",
    "thermal_resistance": "K/W",
    "ohmic_resistance": "Ohm",
    "ambient_temperature": "K",
    "frequency_shift_thermal_coefficient": "GHz/K",
    "threshold_characteristic_temperature": "K",
    "transparency_characteristic_temperature": "K",
}


class Laser:
    """Single-mode semiconductor laser parameters and derived properties.

    All primary parameters can be read and mutated directly via attributes with
    automatic physical bounds validation. Derived properties (such as
    `threshold_carrier_number`) are read-only and update dynamically.
    """

    def __init__(
        self,
        threshold_current: float = 10.0,                        # mA
        transparency_current: float = 9.0,                      # mA
        confinement_factor: float = 0.12,                       # dimensionless
        carrier_lifetime: float = 1.0,                          # ns
        photon_lifetime: float = 0.001,                         # ns
        spontaneous_emission_factor: float = 1.0e-5,            # dimensionless
        gain_compression_factor: float = 10.0,                  # 1/W
        henry_factor: float = 5.0,                              # dimensionless
        initial_photon_number: float = 0.0,                     # dimensionless
        initial_phase: float = 0.0,                             # rad
        initial_carrier_number: float = 5.0e7,                  # dimensionless
        central_wavelength: float = 1550.0,                     # nm
        extraction_efficiency: float = 1.0,                     # dimensionless
        internal_quantum_efficiency: float = 1.0,               # dimensionless
        temperature_rise_time: float = 100.0,                   # ns
        thermal_resistance: float = 100.0,                      # K/W
        ohmic_resistance: float = 5.0,                          # Ohm
        ambient_temperature: float = 295.0,                     # K
        frequency_shift_thermal_coefficient: float = 10.0,      # GHz/K
        threshold_characteristic_temperature: float = 200.0,    # K
        transparency_characteristic_temperature: float = 300.0, # K
    ) -> None:
        # Initialize currents first without cross-check, then validate pair
        self._threshold_current = _validate_positive("threshold_current", threshold_current)
        self._transparency_current = _validate_positive("transparency_current", transparency_current)
        self._check_current_ordering(self._threshold_current, self._transparency_current)

        self.confinement_factor = confinement_factor
        self.carrier_lifetime = carrier_lifetime
        self.photon_lifetime = photon_lifetime
        self.spontaneous_emission_factor = spontaneous_emission_factor
        self.gain_compression_factor = gain_compression_factor
        self.henry_factor = henry_factor
        self.initial_photon_number = initial_photon_number
        self.initial_phase = initial_phase
        self.initial_carrier_number = initial_carrier_number
        self.central_wavelength = central_wavelength
        self.extraction_efficiency = extraction_efficiency
        self.internal_quantum_efficiency = internal_quantum_efficiency
        self.temperature_rise_time = temperature_rise_time
        self.thermal_resistance = thermal_resistance
        self.ohmic_resistance = ohmic_resistance
        self.ambient_temperature = ambient_temperature
        self.frequency_shift_thermal_coefficient = frequency_shift_thermal_coefficient
        self.threshold_characteristic_temperature = threshold_characteristic_temperature
        self.transparency_characteristic_temperature = transparency_characteristic_temperature

    @staticmethod
    def _check_current_ordering(i_th: float, i_tr: float) -> None:
        if i_th <= i_tr:
            raise InvalidParameterError(
                f"threshold_current ({i_th} mA) must be strictly greater than "
                f"transparency_current ({i_tr} mA)."
            )

    # --- Primary mutable parameters ---

    @property
    def threshold_current(self) -> float:
        """Lasing threshold current in mA."""
        return self._threshold_current

    @threshold_current.setter
    def threshold_current(self, value: float) -> None:
        val = _validate_positive("threshold_current", value)
        self._check_current_ordering(val, self._transparency_current)
        self._threshold_current = val

    @property
    def transparency_current(self) -> float:
        """Transparency current in mA."""
        return self._transparency_current

    @transparency_current.setter
    def transparency_current(self, value: float) -> None:
        val = _validate_positive("transparency_current", value)
        self._check_current_ordering(self._threshold_current, val)
        self._transparency_current = val

    @property
    def confinement_factor(self) -> float:
        """Optical confinement factor (0 < Gamma <= 1)."""
        return self._confinement_factor

    @confinement_factor.setter
    def confinement_factor(self, value: float) -> None:
        self._confinement_factor = _validate_unit_interval(
            "confinement_factor", value, strict_positive=True
        )

    @property
    def carrier_lifetime(self) -> float:
        """Carrier lifetime in the active region in ns."""
        return self._carrier_lifetime

    @carrier_lifetime.setter
    def carrier_lifetime(self, value: float) -> None:
        self._carrier_lifetime = _validate_positive("carrier_lifetime", value)

    @property
    def photon_lifetime(self) -> float:
        """Photon lifetime in the resonator in ns."""
        return self._photon_lifetime

    @photon_lifetime.setter
    def photon_lifetime(self, value: float) -> None:
        self._photon_lifetime = _validate_positive("photon_lifetime", value)

    @property
    def spontaneous_emission_factor(self) -> float:
        """Spontaneous emission coupling factor (0 <= beta <= 1)."""
        return self._spontaneous_emission_factor

    @spontaneous_emission_factor.setter
    def spontaneous_emission_factor(self, value: float) -> None:
        self._spontaneous_emission_factor = _validate_unit_interval(
            "spontaneous_emission_factor", value
        )

    @property
    def gain_compression_factor(self) -> float:
        """Nonlinear gain compression factor in 1/W."""
        return self._gain_compression_factor

    @gain_compression_factor.setter
    def gain_compression_factor(self, value: float) -> None:
        self._gain_compression_factor = _validate_non_negative("gain_compression_factor", value)

    @property
    def henry_factor(self) -> float:
        """Linewidth enhancement (Henry) factor."""
        return self._henry_factor

    @henry_factor.setter
    def henry_factor(self, value: float) -> None:
        self._henry_factor = _validate_non_negative("henry_factor", value)

    @property
    def initial_photon_number(self) -> float:
        """Initial photon number in the cavity."""
        return self._initial_photon_number

    @initial_photon_number.setter
    def initial_photon_number(self, value: float) -> None:
        self._initial_photon_number = _validate_non_negative("initial_photon_number", value)

    @property
    def initial_phase(self) -> float:
        """Initial optical field phase in rad."""
        return self._initial_phase

    @initial_phase.setter
    def initial_phase(self, value: float) -> None:
        self._initial_phase = _validate_real("initial_phase", value)

    @property
    def initial_carrier_number(self) -> float:
        """Initial carrier number in the active region."""
        return self._initial_carrier_number

    @initial_carrier_number.setter
    def initial_carrier_number(self, value: float) -> None:
        self._initial_carrier_number = _validate_non_negative("initial_carrier_number", value)

    @property
    def central_wavelength(self) -> float:
        """Central emission wavelength in nm."""
        return self._central_wavelength

    @central_wavelength.setter
    def central_wavelength(self, value: float) -> None:
        self._central_wavelength = _validate_positive("central_wavelength", value)

    @property
    def extraction_efficiency(self) -> float:
        """Optical extraction efficiency (0 <= eta_ex <= 1)."""
        return self._extraction_efficiency

    @extraction_efficiency.setter
    def extraction_efficiency(self, value: float) -> None:
        self._extraction_efficiency = _validate_unit_interval("extraction_efficiency", value)

    @property
    def internal_quantum_efficiency(self) -> float:
        """Internal quantum efficiency (0 <= eta_in <= 1)."""
        return self._internal_quantum_efficiency

    @internal_quantum_efficiency.setter
    def internal_quantum_efficiency(self, value: float) -> None:
        self._internal_quantum_efficiency = _validate_unit_interval("internal_quantum_efficiency", value)

    @property
    def temperature_rise_time(self) -> float:
        """Active layer thermal time constant in ns."""
        return self._temperature_rise_time

    @temperature_rise_time.setter
    def temperature_rise_time(self, value: float) -> None:
        self._temperature_rise_time = _validate_positive("temperature_rise_time", value)

    @property
    def thermal_resistance(self) -> float:
        """Thermal resistance to heat sink in K/W."""
        return self._thermal_resistance

    @thermal_resistance.setter
    def thermal_resistance(self, value: float) -> None:
        self._thermal_resistance = _validate_non_negative("thermal_resistance", value)

    @property
    def ohmic_resistance(self) -> float:
        """Series ohmic resistance in Ohm."""
        return self._ohmic_resistance

    @ohmic_resistance.setter
    def ohmic_resistance(self, value: float) -> None:
        self._ohmic_resistance = _validate_non_negative("ohmic_resistance", value)

    @property
    def ambient_temperature(self) -> float:
        """Ambient / heat sink temperature in K."""
        return self._ambient_temperature

    @ambient_temperature.setter
    def ambient_temperature(self, value: float) -> None:
        self._ambient_temperature = _validate_non_negative("ambient_temperature", value)

    @property
    def frequency_shift_thermal_coefficient(self) -> float:
        """Thermal frequency shift rate in GHz/K."""
        return self._frequency_shift_thermal_coefficient

    @frequency_shift_thermal_coefficient.setter
    def frequency_shift_thermal_coefficient(self, value: float) -> None:
        self._frequency_shift_thermal_coefficient = _validate_non_negative(
            "frequency_shift_thermal_coefficient", value)

    @property
    def threshold_characteristic_temperature(self) -> float:
        """Threshold characteristic temperature T_c^th in K."""
        return self._threshold_characteristic_temperature

    @threshold_characteristic_temperature.setter
    def threshold_characteristic_temperature(self, value: float) -> None:
        self._threshold_characteristic_temperature = _validate_positive(
            "threshold_characteristic_temperature", value)

    @property
    def transparency_characteristic_temperature(self) -> float:
        """Transparency characteristic temperature T_c^tr in K."""
        return self._transparency_characteristic_temperature

    @transparency_characteristic_temperature.setter
    def transparency_characteristic_temperature(self, value: float) -> None:
        self._transparency_characteristic_temperature = _validate_positive(
            "transparency_characteristic_temperature", value)

    # --- Read-only derived physical quantities ---
    @property
    def threshold_carrier_number(self) -> float:
        """Carrier number at lasing threshold (read-only)."""
        return self._carrier_lifetime * self._threshold_current * 1.0e-12 / ELEMENTARY_CHARGE

    @property
    def transparency_carrier_number(self) -> float:
        """Carrier number at transparency (read-only)."""
        return self._carrier_lifetime * self._transparency_current * 1.0e-12 / ELEMENTARY_CHARGE

    @property
    def central_frequency(self) -> float:
        """Central emission frequency in GHz (read-only)."""
        return SPEED_OF_LIGHT / self._central_wavelength

# --- Utility dunder methods ---
    def to_dict(self) -> Dict[str, float]:
        """Return all primary laser parameters as a dictionary."""
        return {name: getattr(self, name) for name in _PARAM_UNITS}

    def summary(self) -> str:
        """Return a formatted plain-text summary of primary and derived parameters."""
        header = f"{'Parameter':<42} | {'Value':<14} | {'Units'}"
        sep = "-" * len(header)
        rows = [header, sep]
        for name, unit in _PARAM_UNITS.items():
            rows.append(f"{name:<42} | {getattr(self, name):<14.6g} | {unit}")
        rows.append(sep)
        rows.append(
            f"{'threshold_carrier_number (derived)':<42} | "
            f"{self.threshold_carrier_number:<14.6g} | dimensionless"
        )
        rows.append(
            f"{'transparency_carrier_number (derived)':<42} | "
            f"{self.transparency_carrier_number:<14.6g} | dimensionless"
        )
        return "\n".join(rows)

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={getattr(self, k)!r}" for k in _PARAM_UNITS)
        return f"Laser({params})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Laser):
            return NotImplemented
        return self.to_dict() == other.to_dict()