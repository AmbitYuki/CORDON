from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ControlConfig:
    dt: float = 0.05
    step: float = 0.1
    horizon: int = 20
    iterations: int = 2
    amax: float = 4.0
    vmax: float = 2.0
    zlo: float = 0.35
    zhi: float = 4.0
    alpha1: float = 2.0
    alpha2: float = 3.0
    filter_range: float = 5.0
    position_cost: float = 7.0
    velocity_cost: float = 0.15
    effort_cost: float = 0.18
    terminal_factor: float = 3.5
    tier_costs: tuple[float, ...] = (8.0, 24.0, 72.0, 216.0)
    tolerance: float = 2e-5
    convex_tolerance: float = 1e-3
    max_solver_iterations: int = 65
    cruise_fraction: float = 0.95
    braking_fraction: float = 0.85

    def __post_init__(self):
        object.__setattr__(self, "tier_costs", tuple(self.tier_costs))
        positive = (
            self.dt,
            self.step,
            self.amax,
            self.vmax,
            self.alpha1,
            self.alpha2,
            self.filter_range,
            self.position_cost,
            self.effort_cost,
            self.terminal_factor,
            self.tolerance,
            self.convex_tolerance,
            *self.tier_costs,
        )
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError("Control scales and solver tolerances must be finite and positive")
        if not (math.isfinite(self.velocity_cost) and self.velocity_cost >= 0):
            raise ValueError("velocity_cost must be finite and nonnegative")
        if not (math.isfinite(self.zlo) and math.isfinite(self.zhi) and self.zlo < self.zhi):
            raise ValueError("Expected finite zlo < zhi")
        if not all(
            type(x) is int and x >= 1
            for x in (self.horizon, self.iterations, self.max_solver_iterations)
        ):
            raise ValueError("Horizon and iteration counts must be positive integers")
        if len(self.tier_costs) != 4 or any(
            a >= b for a, b in zip(self.tier_costs, self.tier_costs[1:])
        ):
            raise ValueError("Expected four strictly increasing tier costs")
        if not (0 < self.cruise_fraction <= 1 and 0 < self.braking_fraction <= 1):
            raise ValueError("Control fractions must be within (0, 1]")
