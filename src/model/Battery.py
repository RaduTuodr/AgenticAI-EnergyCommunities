from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Battery:
    """
    BESS Model
    Attributes:
        model_id: Unique model identifier (e.g., 1 to 8).
        name: Commercial or catalog name of the battery model.
        capacity: Nominal energy storage capacity in kWh.
        max_charge: Maximum charging power in kW.
        max_discharge: Maximum discharging power in kW.
        efficiency: Round-trip charging/discharging efficiency (0.0 to 1.0).
        current_charge: Current energy stored in the battery in kWh.
        initial_charge: Starting charge at period 1 in kWh.
        final_charge: Target required charge at period 96 in kWh.
    """

    model_id: int
    name: str
    capacity: float
    max_charge: float
    max_discharge: float
    efficiency: float
    current_charge: float = 0.0
    initial_charge: float = 0.0
    final_charge: float = 0.0
    min_soc_kwh: float = 0.0
    max_soc_kwh: float | None = None

    last_energy_absorbed: float = 0.0
    last_energy_delivered: float = 0.0

    def __post_init__(self) -> None:
        if self.max_soc_kwh is None:
            self.max_soc_kwh = self.capacity
        if not (0.0 <= self.min_soc_kwh <= self.max_soc_kwh <= self.capacity):
            raise ValueError(
                f"Invalid SoC bounds [{self.min_soc_kwh}, {self.max_soc_kwh}] for capacity {self.capacity}"
            )
        if self.current_charge == 0.0 and self.initial_charge > 0.0:
            self.current_charge = self.initial_charge
        self.current_charge = min(max(self.current_charge, self.min_soc_kwh), self.max_soc_kwh)

    @property
    def soc(self) -> float:
        if self.capacity <= 0:
            return 0.0
        return self.current_charge / self.capacity

    @property
    def available_capacity(self) -> float:
        """Remaining capacity that can be stored up to max_soc_kwh (in kWh)."""
        upper = self.capacity if self.max_soc_kwh is None else self.max_soc_kwh
        return max(0.0, upper - self.current_charge)

    @property
    def available_energy(self) -> float:
        """Energy currently available to discharge down to min_soc_kwh (in kWh)."""
        return max(0.0, self.current_charge - self.min_soc_kwh)

    def charge(self, power_kw: float, duration_hours: float = 0.25) -> float:
        """Charge the battery with the given power for a time interval."""

        if self.available_capacity <= 0:
            self.last_energy_absorbed = 0.0
            return 0.0

        actual_power = min(power_kw, self.max_charge)
        offered_energy = actual_power * duration_hours
        potential_stored = offered_energy * self.efficiency

        if potential_stored > self.available_capacity:
            stored_energy = self.available_capacity
            absorbed_energy = stored_energy / self.efficiency
        else:
            stored_energy = potential_stored
            absorbed_energy = offered_energy

        self.current_charge += stored_energy
        self.last_energy_absorbed = absorbed_energy
        return stored_energy

    def discharge(self, power_kw: float, duration_hours: float = 0.25) -> float:
        """Discharge the battery with the given power for a time interval."""

        requested_power = min(power_kw, self.max_discharge)
        requested_delivered_energy = requested_power * duration_hours
        needed_drawn_energy = requested_delivered_energy / self.efficiency

        if needed_drawn_energy > self.available_energy:
            drawn_energy = self.available_energy
            delivered_energy = drawn_energy * self.efficiency
        else:
            drawn_energy = needed_drawn_energy
            delivered_energy = requested_delivered_energy

        self.current_charge -= drawn_energy
        self.last_energy_delivered = delivered_energy
        return delivered_energy

    def reset(self) -> None:
        """Reset the battery charge back to its initial charge state."""
        upper = self.capacity if self.max_soc_kwh is None else self.max_soc_kwh
        self.current_charge = min(max(self.initial_charge, self.min_soc_kwh), upper)

    @classmethod
    def from_dict(cls, model_id: int, data: dict[str, Any]) -> Battery:
        """Factory method to instantiate a Battery from a specification dict."""
        cap = float(data.get("capacity_kwh", data.get("capacity", 0.0)))
        init_charge = float(data.get("initial_charge_kwh", data.get("initial_charge", cap / 2.0)))
        final_charge = float(data.get("final_charge_kwh", data.get("final_charge", cap / 2.0)))
        min_soc = float(data.get("min_soc_kwh", 0.0))
        max_soc = float(data.get("max_soc_kwh", cap))

        return cls(
            model_id=int(model_id),
            name=str(data.get("name", f"Model {model_id}")),
            capacity=cap,
            max_charge=float(data.get("max_charge_kw", data.get("max_charge", 0.0))),
            max_discharge=float(data.get("max_discharge_kw", data.get("max_discharge", 0.0))),
            efficiency=float(data.get("efficiency", 1.0)),
            current_charge=init_charge,
            initial_charge=init_charge,
            final_charge=final_charge,
            min_soc_kwh=min_soc,
            max_soc_kwh=max_soc,
        )
