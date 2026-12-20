from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np
from numpy.random import Generator

from ..core import Array, Entity, Scene
from .config import WorldConfig


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    name: str
    fleet: int
    buildings: tuple[int, int]
    ground: tuple[int, int] = (0, 0)
    intruders: int = 0
    gates: int = 0
    gusts: tuple[int, int] = (0, 0)


SCENARIOS = {
    "S1": ScenarioSpec("Static", 5, (2, 4)),
    "S2": ScenarioSpec("Traffic", 6, (1, 2), (1, 3)),
    "S3": ScenarioSpec("Intruder", 6, (1, 2), intruders=1),
    "S4": ScenarioSpec("Gates", 8, (1, 2), gates=2),
    "S5": ScenarioSpec("Gust", 6, (1, 2), gusts=(1, 2)),
    "S6": ScenarioSpec("Mixed", 8, (3, 3), (1, 1), 1, 2, (1, 1)),
}


@dataclass(frozen=True, slots=True)
class Track:
    origin: Array
    velocity: Array
    turn_time: float = np.inf
    exit_velocity: Array | None = None

    def at(self, elapsed: float) -> tuple[Array, Array]:
        if elapsed < self.turn_time or self.exit_velocity is None:
            return self.origin + elapsed * self.velocity, self.velocity
        corner = self.origin + self.turn_time * self.velocity
        return corner + (elapsed - self.turn_time) * self.exit_velocity, self.exit_velocity


@dataclass(frozen=True, slots=True)
class Scenario:
    initial: Scene
    tracks: dict[str, Track]


def _rotation(yaw: float) -> Array:
    c, s = cos(yaw), sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _body(
    name: str,
    kind: str,
    position: Array,
    axes: tuple[float, float, float],
    config: WorldConfig,
    velocity: Array | None = None,
    yaw: float = 0.0,
    aperture: float = 0.0,
    gust: Array | None = None,
) -> Entity:
    rotation = _rotation(yaw)
    moving = kind in {"uav", "ground", "intruder"}
    return Entity(
        name,
        kind,
        position,
        np.zeros(3) if velocity is None else velocity,
        (rotation * np.square(axes)) @ rotation.T,
        np.eye(3) * config.position_noise**2,
        vel_cov=np.eye(3) * (config.velocity_noise**2 if moving else 0.0),
        acc_cov=np.eye(3) * (config.acceleration_noise**2 if moving else 0.0),
        normal=rotation[:, 0],
        aperture=aperture,
        gust=np.zeros(3) if gust is None else gust,
    )


def _sample_buildings(
    rng: Generator,
    total: int,
    length: float,
    gated: bool,
    config: WorldConfig,
    tracks: dict[str, Track],
    gusts: list[Entity],
) -> list[Entity]:
    buildings: list[Entity] = []
    for index in range(total):
        for _ in range(256):
            x = rng.uniform(5.0 if gated else 4.1, length - 3.7)
            y = rng.choice((-1, 1)) * rng.uniform(3.35, 5.7) if gated else rng.uniform(-3.2, 3.2)
            lateral = rng.uniform(0.5, 1.0)
            axial = rng.uniform(0.6, 1.05)
            height = rng.uniform(1.0, 1.6)
            pos = np.array([x, y, height])
            if any(np.linalg.norm(pos[:2] - obj.pos[:2]) < 2.6 for obj in [*buildings, *gusts]):
                continue
            if any(_track_distance(pos, track) < 1.45 for track in tracks.values()):
                continue
            buildings.append(
                _body(
                    f"S{index + 1}",
                    "building",
                    pos,
                    (axial, lateral, height),
                    config,
                    yaw=rng.uniform(-pi, pi),
                )
            )
            break
        else:
            raise RuntimeError("building placement exhausted the rejection budget")
    return buildings


def _track_distance(pos: Array, track: Track) -> float:
    offset = pos[:2] - track.origin[:2]
    v = track.velocity[:2]
    t = np.clip(offset @ v / (v @ v), 0.0, track.turn_time)
    return float(np.linalg.norm(offset - t * v))


def generate(
    scenario: str,
    rng: Generator,
    config: WorldConfig,
    n: int | None = None,
) -> Scenario:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    spec = SCENARIOS[scenario]
    n = spec.fleet if n is None else n
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")
    entities: dict[str, Entity] = {}
    goals: dict[str, Array] = {}
    tracks: dict[str, Track] = {}
    length = rng.uniform(18, 24)
    offset = rng.uniform(-0.45, 0.45)
    displacement = np.array([np.sqrt(length**2 - offset**2), offset, 0.0])
    half_width = (n - 1) * config.spacing / 2
    for i in range(n):
        uid = f"U{i}"
        start = np.array([0.0, i * config.spacing - half_width, 1.5])
        entities[uid] = _body(uid, "uav", start, (config.radius,) * 3, config)
        goals[uid] = start + displacement

    for i in range(spec.gates):
        gid = f"G{i + 1}"
        pos = np.array([0.34 * (i + 1) * length, rng.uniform(-0.25, 0.25), 1.5])
        diameter = rng.uniform(1.6, 2.2)
        outer = diameter / 2 + 2 * config.gate_tube
        entities[gid] = _body(
            gid,
            "gate",
            pos,
            (np.sqrt(config.gate_tube * outer), outer, outer),
            config,
            yaw=rng.uniform(-8, 8) * pi / 180,
            aperture=diameter,
        )

    num_ground = int(rng.integers(spec.ground[0], spec.ground[1] + 1))
    for i in range(num_ground):
        name = f"T{i + 1}"
        x = length * (0.25 + 0.53 * (i + rng.uniform(0.2, 0.8)) / num_ground)
        sign = rng.choice((-1, 1))
        speed = rng.uniform(0.8, 2.0)
        crossing = x / 1.65 + rng.uniform(-1.5, 2.5)
        velocity = np.array([0.0, sign * speed, 0.0])
        start = np.array([x, 0.0, 0.78]) - crossing * velocity
        turn = crossing + (half_width + 2.0) / speed
        exit_velocity = _rotation(sign * pi / 8) @ velocity
        tracks[name] = Track(start, velocity, turn, exit_velocity)
        entities[name] = _body(
            name, "ground", start, (0.68, 0.4, 0.78), config, velocity, yaw=pi / 2
        )

    for i in range(spec.intruders):
        name = f"D{i + 1}"
        speed = rng.uniform(1.2, 2.2)
        bearing = rng.uniform(-pi / 4, pi / 4)
        velocity = -speed * np.array([cos(bearing), sin(bearing), 0.0])
        x = length * rng.uniform(0.23, 0.30) if spec.gates else length * rng.uniform(0.35, 0.60)
        intercept = np.array([x, rng.uniform(-0.65, 0.65), rng.uniform(1.35, 1.65)])
        start = intercept - (x / 1.7 + rng.uniform(-0.3, 0.6)) * velocity
        tracks[name] = Track(start, velocity)
        entities[name] = _body(
            name, "intruder", start, (0.27, 0.20, 0.17), config, velocity, yaw=bearing
        )

    gusts: list[Entity] = []
    num_gusts = int(rng.integers(spec.gusts[0], spec.gusts[1] + 1))
    for i in range(num_gusts):
        name = f"W{i + 1}"
        sign = rng.choice((-1, 1))
        x = length * (0.24 + 0.50 * (i + rng.uniform(0.25, 0.75)) / num_gusts)
        y = sign * rng.uniform(3.25, 4.3) if spec.gates else rng.uniform(-2.0, 2.0)
        gust = np.array([0.0, rng.choice((-1, 1)) * rng.uniform(2.0, 4.0), 0.0])
        axes = (rng.uniform(0.9, 1.6), rng.uniform(0.8, 1.2), rng.uniform(0.6, 1.0))
        entities[name] = _body(name, "gust", np.array([x, y, 1.5]), axes, config, gust=gust)
        gusts.append(entities[name])

    count = int(rng.integers(spec.buildings[0], spec.buildings[1] + 1))
    for building in _sample_buildings(rng, count, length, bool(spec.gates), config, tracks, gusts):
        entities[building.id] = building

    return Scenario(Scene(0.0, entities, goals), tracks)
