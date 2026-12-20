from __future__ import annotations

from dataclasses import dataclass, fields
from math import isfinite


@dataclass(frozen=True, slots=True)
class WorldConfig:
    dt: float = 0.05
    radius: float = 0.14
    amax: float = 4.0
    vmax: float = 2.0
    goal_tolerance: float = 0.45
    position_noise: float = 0.05
    velocity_noise: float = 0.1
    acceleration_noise: float = 0.02
    wind_std: float = 0.08
    wind_tau: float = 0.65
    wind_shared: float = 0.6
    wind_limit: float = 0.4
    thrust_lag: float = 0.12
    spacing: float = 1.4
    gate_tube: float = 0.065

    def __post_init__(self) -> None:
        for attr in fields(self):
            value = getattr(self, attr.name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{attr.name} must be finite and nonnegative")
        for name in ("dt", "radius", "amax", "vmax", "goal_tolerance", "wind_tau", "gate_tube"):
            if getattr(self, name) == 0:
                raise ValueError(f"{name} must be positive")
        if self.wind_shared > 1:
            raise ValueError("wind_shared must be in [0,1]")
        if self.spacing <= 2 * self.radius:
            raise ValueError("initial spacing must exceed the vehicle diameter")
