from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from cordon.core import Array, CLASSES, Entity, Event, Proposal, Reply, Scene
from cordon.geometry import GeometryConfig, compile_matrix, floor_matrix

from .records import Record
from .search import batch_search


class Backend(Protocol):
    def propose(self, scene: Scene, event: Event | None, endpoint: str) -> Reply: ...


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    dt: float = 0.05
    period: float = 0.1
    horizon: int = 4
    duration: float = 3.6
    amax: float = 4.0
    position_std: float = 0.05
    velocity_std: float = 0.1
    wind_std: float = 0.24
    wind_time: float = 0.75

    def __post_init__(self) -> None:
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("horizon must be a positive integer")
        for v in (self.dt, self.period, self.duration, self.amax, self.wind_time):
            if not np.isfinite(v) or v <= 0:
                raise ValueError("timesteps and limits must be positive and finite")
        for v in (self.position_std, self.velocity_std, self.wind_std):
            if not np.isfinite(v) or v < 0:
                raise ValueError("standard deviations must be finite and non-negative")

    @property
    def steps(self) -> int:
        return int(np.ceil(self.duration / self.dt))


@dataclass(frozen=True, slots=True)
class Encounter:
    scene: Scene
    observed: Entity
    constraint: Entity
    frame: Array
    relative: Array
    velocity: Array
    contact: float
    lag: float

    @property
    def blocked_gate(self) -> bool:
        return self.observed.kind == "gate"


def make_encounter(
    kind: str, rng: np.random.Generator, config: ProbeConfig, geometry: GeometryConfig
) -> Encounter:
    """Planar encounters with a single controlled degree of freedom in the relative frame."""
    if kind not in CLASSES:
        raise ValueError(f"unsupported class {kind!r}")
    covariance = np.eye(3) * config.position_std**2
    speed = rng.uniform(1.1, 1.9)
    ego = Entity(
        "U0",
        "uav",
        np.array([0.0, 0.0, 1.5]),
        np.array([speed, 0.0, 0.0]),
        geometry.radius**2 * np.eye(3),
        covariance,
    )
    names = {
        "building": "S1",
        "ground": "V1",
        "intruder": "D1",
        "gate": "G1",
        "gust": "W1",
        "uav": "U1",
    }
    other_velocity = np.zeros(3)
    gust = np.zeros(3)
    aperture = 0.0
    radius = geometry.radius
    if kind == "building":
        radius = rng.uniform(0.48, 1.05)
    elif kind == "ground":
        radius = rng.uniform(0.35, 0.65)
        other_velocity[1] = rng.choice((-1, 1)) * rng.uniform(0.8, 2.0)
    elif kind == "intruder":
        radius = rng.uniform(0.15, 0.32)
        bearing = rng.uniform(-np.pi / 4, np.pi / 4)
        other_velocity = -rng.uniform(1.2, 2.2) * np.array([np.cos(bearing), np.sin(bearing), 0.0])
    elif kind == "uav":
        bearing = rng.uniform(np.pi / 3, 5 * np.pi / 3)
        other_velocity = rng.uniform(0.8, 1.7) * np.array([np.cos(bearing), np.sin(bearing), 0.0])
    elif kind == "gust":
        radius = rng.uniform(0.5, 1.0)
        gust[1] = -rng.uniform(2.0, 4.0)
    elif kind == "gate":
        aperture = rng.uniform(1.6, 2.2)

    relative_v = ego.vel - other_velocity
    forward = relative_v / np.linalg.norm(relative_v)
    lateral = np.array([-forward[1], forward[0], 0.0])
    approach = rng.uniform(1.45, 2.45)
    offset = rng.uniform(0.0, 0.65 * (radius + geometry.radius))
    if kind == "gate":
        forward, lateral = lateral, -forward
        offset = 0.0
    basis = np.stack([forward, lateral])
    relative_p = -approach * relative_v + offset * lateral
    location = ego.pos - relative_p
    extent = np.eye(3) * radius**2
    if kind == "gate":
        extent = (
            np.diag(
                [geometry.tube, aperture / 2 + 2 * geometry.tube, aperture / 2 + 2 * geometry.tube]
            )
            ** 2
        )
    target = Entity(
        names[kind],
        kind,
        location,
        other_velocity,
        extent,
        covariance,
        aperture=aperture,
        gust=gust,
    )
    relations = ()
    solid = target
    if kind == "gate":
        relations = ((ego.id, "passes-through", target.id),)
        solid = replace(target, id="U1", kind="uav", aperture=0.0, extent=ego.extent)
    entities = {ego.id: ego, target.id: target, solid.id: solid}
    scene = Scene(0.0, entities, {ego.id: np.array([12.0, 0.0, 1.5])}, relations)
    return Encounter(
        scene,
        target,
        solid,
        basis,
        basis @ relative_p,
        basis @ relative_v,
        radius + geometry.radius,
        rng.uniform(0.08, 0.22),
    )


def _batch_noise(
    kind: str,
    seed: int,
    index: int,
    rollouts: int,
    config: ProbeConfig,
) -> Array:
    rng = np.random.default_rng(np.random.SeedSequence([seed, CLASSES.index(kind), index, 1]))
    samples = rng.standard_normal((rollouts, config.steps, 5))
    samples[:, :, :2] *= np.sqrt(2.0) * config.position_std
    samples[:, :, 2:4] *= np.sqrt(2.0) * config.velocity_std
    decay = np.exp(-config.dt / config.wind_time)
    samples[:, 0, 4] *= config.wind_std
    for step in range(1, config.steps):
        samples[:, step, 4] = (
            decay * samples[:, step - 1, 4]
            + config.wind_std * np.sqrt(1 - decay**2) * samples[:, step, 4]
        )
    return samples.transpose(1, 0, 2)


def _segments(x: Array, y: Array, dx: Array, dy: Array) -> Array:
    """Minimum separation along a relative displacement, including both endpoints."""
    ratio = np.clip(-(x * dx + y * dy) / np.maximum(dx * dx + dy * dy, 1e-15), 0.0, 1.0)
    return np.hypot(x + ratio * dx, y + ratio * dy)


class ReferencePlanner:
    """A single acceleration block, with a new constrained solution at every sample."""

    def __init__(self, config: ProbeConfig):
        self.h = config.period * np.arange(1, config.horizon + 1)
        self.b = 0.5 * self.h**2
        self.kp = self.b.sum()
        self.kv = self.b @ self.h + 0.2 * self.h.sum()
        self.hessian = self.b @ self.b + 0.2 * (self.h @ self.h) + 0.04
        self.amax = config.amax

    def command(
        self,
        x: Array,
        y: Array,
        vx: Array,
        vy: Array,
        ref: Array,
        vref: Array,
        inverse: Array,
        compliance: Array,
        floor_radius: Array,
    ) -> Array:
        nominal = (self.kp * (ref - y) + self.kv * (vref - vy)) / self.hessian
        x_path = x[..., None] + vx[..., None] * self.h
        a = inverse[:, 0, 0, None, None]
        b = inverse[:, 0, 1, None, None]
        c = inverse[:, 1, 1, None, None]
        discriminant = c - (a * c - b**2) * x_path**2
        exterior = (-b * x_path + np.sqrt(np.maximum(discriminant, 0))) / c
        required = (exterior - y[..., None] - vy[..., None] * self.h) / self.b
        bound = np.max(np.where(discriminant >= 0, required, -np.inf), axis=-1)
        u = nominal + compliance * np.maximum(bound - nominal, 0.0)
        circle = floor_radius[:, None, None] ** 2 - x_path**2
        required_floor = (
            np.sqrt(np.maximum(circle, 0)) - y[..., None] - vy[..., None] * self.h
        ) / self.b
        hard_bound = np.max(np.where(circle >= 0, required_floor, -np.inf), axis=-1)
        return np.clip(np.maximum(u, hard_bound), -self.amax, self.amax)


class ProbeBatch:
    def __init__(
        self,
        encounters: list[Encounter],
        proposals: list[Proposal],
        noise: Array,
        config: ProbeConfig,
        geometry: GeometryConfig,
    ):
        self.encounters, self.proposals = encounters, proposals
        self.noise, self.config, self.geometry = noise, config, geometry
        self.planner = ReferencePlanner(config)
        self.floors = [floor_matrix(e.constraint, geometry) for e in encounters]
        self.floor_radius = np.sqrt(np.asarray(self.floors)[:, 0, 0])
        self.positions = np.array([e.relative for e in encounters])
        self.velocities = np.array([e.velocity for e in encounters])
        self.contacts = np.array([e.contact for e in encounters])
        self.lags = 1 - np.exp(-config.dt / np.array([e.lag for e in encounters]))
        self.gusts = np.array([e.observed.gust[1] for e in encounters])
        self.compliance = np.array(
            [
                1.0 if p.token.mode == "hard" else 1.0 - 1.0 / (5 + 4 * p.token.tier)
                for p in proposals
            ]
        )

    def _inverse(self, row: int, magnitude: float) -> Array:
        e = self.encounters[row]
        token = replace(self.proposals[row].token, id=e.constraint.id, mag=magnitude)
        q = compile_matrix(e.constraint, self.floors[row], token, self.geometry)
        return e.frame @ np.linalg.inv(q) @ e.frame.T

    def __call__(self, rows: NDArray[np.int64], magnitudes: Array) -> Array:
        dt = self.config.dt
        noise = self.noise[:, rows]
        inverse = np.stack(
            [self._inverse(i, value) for i, value in zip(rows, magnitudes, strict=True)]
        )
        x0, y0 = self.positions[rows].T[..., None]
        vx, vref = self.velocities[rows].T[..., None]
        x, y, vy = x0, y0, vref
        lag = self.lags[rows, None]
        contact = self.contacts[rows, None]
        compliance = self.compliance[rows, None]
        floor_radius = self.floor_radius[rows]
        gust = self.gusts[rows, None]
        thrust = np.zeros_like(y)
        minimum = np.hypot(x, y)
        for step, noise_step in enumerate(noise):
            nx, ny, nvx, nvy, wind = np.moveaxis(noise_step, -1, 0)
            command = self.planner.command(
                x + nx,
                y + ny,
                vx + nvx,
                vy + nvy,
                y0 + step * dt * vref,
                vref,
                inverse,
                compliance,
                floor_radius,
            )
            thrust = thrust + lag * (command - thrust)
            accel = (
                thrust + wind + np.where(np.hypot(x, y) < contact - self.geometry.radius, gust, 0)
            )
            dx = vx * dt
            dy = vy * dt + 0.5 * accel * dt**2
            minimum = np.minimum(minimum, _segments(x, y, dx, dy))
            x, y, vy = x + dx, y + dy, vy + accel * dt
        return np.min(minimum - contact, axis=1)


def generate_records(
    backend: Backend,
    kind: str,
    count: int,
    seed: int,
    rollouts: int = 10,
    *,
    exhaustive: bool = False,
    config: ProbeConfig = ProbeConfig(),
    geometry: GeometryConfig | None = None,
    batch_size: int = 128,
) -> list[Record]:
    """Generate bounded-memory probe batches with seed streams independent of batch size."""
    if min(count, rollouts, batch_size) < 1 or seed < 0:
        raise ValueError(
            "count, rollouts and batch_size must be positive; seed must be non-negative"
        )
    if kind not in CLASSES:
        raise ValueError(f"unsupported class {kind!r}")
    geometry = geometry or GeometryConfig()
    results = []
    for first in range(0, count, batch_size):
        encounters, proposals, noise = [], [], []
        for index in range(first, min(first + batch_size, count)):
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, CLASSES.index(kind), index, 0])
            )
            encounter = make_encounter(kind, rng, config, geometry)
            reply = backend.propose(encounter.scene, None, "deliberative")
            matching = [p for p in reply.proposals if p.token.id == encounter.observed.id]
            if len(matching) != 1:
                raise ValueError(f"expected exactly one proposal for {encounter.observed.id}")
            encounters.append(encounter)
            proposals.append(matching[0])
            noise.append(_batch_noise(kind, seed, index, rollouts, config))
        evaluate = ProbeBatch(encounters, proposals, np.stack(noise, axis=1), config, geometry)
        searches = batch_search(len(encounters), evaluate, exhaustive=exhaustive)
        for j, search in enumerate(searches):
            results.append(
                Record(kind, seed, first + j, proposals[j], search.oracle, rollouts, search.trials)
            )
    return results
