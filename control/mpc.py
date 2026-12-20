from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import numpy as np

from ..core import Array, Entity, Obstacle
from .barrier import FilterResult, filter_action
from .config import ControlConfig
from .kinematics import Envelope, Kinematics, Trajectory
from .program import HorizonProgram
from .support import predict


@dataclass(frozen=True, slots=True)
class PlanResult:
    u: Array
    feasible: bool
    positions: Array
    status: str
    velocities: Array
    controls: Array
    iterations: int
    max_slack: float
    speed_recovery: bool
    altitude_recovery: bool
    strict_feasible: bool


@lru_cache(maxsize=32)
def _program(config: ControlConfig) -> HorizonProgram:
    return HorizonProgram(Kinematics(config))


class Controller:
    """One persistent nominal trajectory per vehicle, read-only dynamics shared across vehicles."""

    def __init__(self, config: ControlConfig = ControlConfig()):
        self.config = config
        self._program = _program(config)
        self._previous: Trajectory | None = None

    def reset(self):
        self._previous = None

    def _result(
        self,
        traj: Trajectory,
        envelope: Envelope,
        feasible: bool,
        status: str,
        iterations: int,
        slack: float,
        cap: float,
        floor: float,
    ) -> PlanResult:
        self._previous = traj if feasible else None
        tol = self.config.tolerance
        strict = feasible and bool(
            (np.linalg.norm(traj.velocities, axis=1) <= cap + tol).all()
            and (traj.positions[:, 2] >= floor - tol).all()
        )
        return PlanResult(
            traj.controls[0].copy(),
            feasible,
            traj.positions.copy(),
            status,
            traj.velocities.copy(),
            traj.controls.copy(),
            iterations,
            slack,
            envelope.speed_recovery,
            envelope.altitude_recovery,
            strict,
        )

    def plan(
        self,
        ego: Entity,
        target: Array,
        obstacles: tuple[Obstacle, ...],
        speed_cap: float,
        alt_floor: float,
    ) -> PlanResult:
        target = np.asarray(target, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Expected a finite three-dimensional target")
        if not (isfinite(speed_cap) and speed_cap > 0 and isfinite(alt_floor)):
            raise ValueError("Invalid speed cap or altitude floor")
        cfg = self.config
        motion = self._program.motion
        cap = min(speed_cap, cfg.vmax)
        floor = max(alt_floor, cfg.zlo)
        envelope = motion.envelope(ego, cap, floor)
        if floor > cfg.zhi:
            return self._result(
                motion.brake(ego), envelope, False, "AltitudeConflict", 0, 0.0, cap, floor
            )
        reference, velocity = motion.reference(ego, target, cap)
        free = motion.free(ego, reference, velocity)
        pairs = predict(ego, obstacles, motion.times, envelope, cfg)
        if motion.within_bounds(free, envelope) and (
            pairs is None or pairs.distance2(free.positions).min() >= 1.0
        ):
            return self._result(free, envelope, True, envelope.label, 0, 0.0, cap, floor)

        nominal = (
            motion.project_nominal(ego, self._previous)
            if self._previous is not None
            else free.positions
        )
        if pairs is not None:
            if self._previous is None or pairs.distance2(nominal).min() < 0.9:
                nominal = pairs.detour(ego, free.positions)
        best = None
        gap = 0.0
        for k in range(1, cfg.iterations + 1):
            planes = pairs.supports(nominal, ego.pos) if pairs is not None else None
            status, candidate, slack = self._program.run(ego, reference, velocity, envelope, planes)
            if candidate is None:
                if best is not None:
                    break
                if k < cfg.iterations and pairs is not None:
                    nominal = motion.brake(ego).positions
                    continue
                return self._result(motion.brake(ego), envelope, False, status, k, 0.0, cap, floor)
            best = candidate
            gap = slack
            if (
                planes is None
                or np.max(np.abs(candidate.positions - nominal)) < cfg.convex_tolerance
            ):
                break
            nominal = candidate.positions
        return self._result(best, envelope, True, envelope.label, k, gap, cap, floor)

    def filter(
        self, ego: Entity, reference: Array, obstacles: tuple[Obstacle, ...]
    ) -> FilterResult:
        return filter_action(ego, reference, obstacles, self.config)
