from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import Array, Entity
from .config import ControlConfig


@dataclass(frozen=True, slots=True)
class Envelope:
    speed: Array
    altitude: Array
    speed_recovery: bool
    altitude_recovery: bool

    @property
    def label(self) -> str:
        suffix = ("Speed" if self.speed_recovery else "") + (
            "Altitude" if self.altitude_recovery else ""
        )
        return f"{suffix}Recovery" if suffix else "Solved"


@dataclass(frozen=True, slots=True)
class Trajectory:
    positions: Array
    velocities: Array
    controls: Array


class Kinematics:
    def __init__(self, config: ControlConfig):
        self.cfg = config
        h = config.horizon
        self.times = config.step * np.arange(1, h + 1, dtype=float)
        diff = np.subtract.outer(np.arange(h), np.arange(h))
        self.position_map = np.maximum(0.0, diff + 0.5) * config.step**2
        self.velocity_map = (diff >= 0) * config.step
        self.wp = np.full(h, config.position_cost, dtype=float)
        self.wp[-1] *= config.terminal_factor
        self.wv = np.full(h, config.velocity_cost, dtype=float)
        p = self.position_map
        v = self.velocity_map
        wp_t = p.T * self.wp
        wv_t = v.T * self.wv
        hessian = wp_t @ p + wv_t @ v + config.effort_cost * np.eye(h)
        self.kp, self.kv = np.split(
            np.linalg.solve(hessian, np.column_stack((wp_t, wv_t))), 2, axis=1
        )

    def integrate(self, ego: Entity, controls: Array) -> Trajectory:
        p = ego.pos + self.times[:, None] * ego.vel + self.position_map @ controls
        v = ego.vel + self.velocity_map @ controls
        return Trajectory(p, v, controls)

    def free(self, ego: Entity, ref: Array, desired_velocity: Array) -> Trajectory:
        drift = ego.pos + self.times[:, None] * ego.vel
        controls = self.kp @ (ref - drift) + self.kv @ (desired_velocity - ego.vel)
        return self.integrate(ego, controls)

    def brake(self, ego: Entity) -> Trajectory:
        speed = float(np.linalg.norm(ego.vel))
        remaining = np.maximum(0, speed - self.cfg.amax * self.times)
        accelerations = np.diff(remaining, prepend=speed) / self.cfg.step
        return self.integrate(ego, accelerations[:, None] * ego.vel / max(speed, 1e-12))

    def project_nominal(self, ego: Entity, previous: Trajectory) -> Array:
        shift = self.cfg.dt / self.cfg.step
        base = int(shift)
        part = shift - base
        old = np.vstack((previous.controls, np.zeros(3)))
        now = np.minimum(np.arange(self.cfg.horizon) + base, self.cfg.horizon)
        nxt = np.minimum(now + 1, self.cfg.horizon)
        controls = (1 - part) * old[now] + part * old[nxt]
        return self.integrate(ego, controls).positions

    def envelope(self, ego: Entity, speed_cap: float, alt_floor: float) -> Envelope:
        c = self.cfg
        speed = float(np.linalg.norm(ego.vel))
        z = float(ego.pos[2])
        speed_cap = min(c.vmax, speed_cap)
        alt_floor = max(c.zlo, alt_floor)
        lowering = speed - speed_cap > c.amax * c.step + c.tolerance
        if lowering:
            speed_profile = np.maximum(speed_cap, speed - c.amax * c.braking_fraction * self.times)
        else:
            speed_profile = np.full(c.horizon, speed_cap)
        rising = alt_floor > max(c.zlo, z + ego.vel[2] * c.step + 0.5 * c.amax * c.step**2)
        if rising:
            climb = c.amax * 0.4
            start_v = min(0.0, ego.vel[2])
            ramp_end = (0.5 * speed_cap - start_v) / climb
            t = np.minimum(self.times, ramp_end)
            achievable = z + start_v * t + 0.5 * climb * t**2 + 0.5 * speed_cap * (self.times - t)
            altitude = np.maximum(c.zlo, np.minimum(alt_floor, achievable))
        else:
            altitude = np.full(c.horizon, alt_floor)
        return Envelope(speed_profile, altitude, lowering, bool(rising))

    def reference(self, ego: Entity, target: Array, cap: float) -> tuple[Array, Array]:
        delta = target - ego.pos
        distance = float(np.linalg.norm(delta))
        direction = delta / max(distance, 1e-12)
        cruise = self.cfg.cruise_fraction * min(self.cfg.vmax, cap)
        accel = 0.65 * self.cfg.amax
        start_v = max(0.0, float(ego.vel @ direction))
        ramp_end = max(0.0, cruise - start_v) / accel
        t = np.minimum(self.times, ramp_end)
        path = np.minimum(distance, cruise * self.times - accel * t * (ramp_end - 0.5 * t))
        p = ego.pos + path[:, None] * direction
        v = (np.diff(path, prepend=0.0) / self.cfg.step)[:, None] * direction
        return p, v

    def within_bounds(self, traj: Trajectory, envelope: Envelope) -> bool:
        c = self.cfg
        z = traj.positions[:, 2]
        return bool(
            (z >= envelope.altitude - c.tolerance).all()
            and (z <= c.zhi + c.tolerance).all()
            and (
                np.einsum("ij,ij->i", traj.controls, traj.controls) <= (c.amax + c.tolerance) ** 2
            ).all()
            and (
                np.einsum("ij,ij->i", traj.velocities, traj.velocities)
                <= (envelope.speed + c.tolerance) ** 2
            ).all()
        )
