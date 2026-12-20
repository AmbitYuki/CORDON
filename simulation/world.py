from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Self

import numpy as np

from ..core import CLASSES, Array, Edge, Entity, Scene
from .config import WorldConfig
from .contacts import Contacts
from .dynamics import EstimationError, Wind, integrate
from .scenarios import Scenario, Track, generate


def _validate(scene: Scene) -> None:
    if not np.isfinite(scene.time):
        raise ValueError("scene time must be finite")
    vehicles = {e.id for e in scene.entities.values() if e.kind == "uav"}
    if not vehicles or vehicles != set(scene.goals):
        raise ValueError("provide one goal for each UAV")
    for key, entity in scene.entities.items():
        if key != entity.id or entity.kind not in CLASSES:
            raise ValueError(f"inconsistent entity {key}")
        vectors = [entity.pos, entity.vel, entity.acc, entity.gust, entity.normal]
        if key in vehicles:
            vectors.append(scene.goals[key])
        if any(np.shape(v) != (3,) or not np.all(np.isfinite(v)) for v in vectors):
            raise ValueError(f"invalid vector at {key}")
        if entity.extent.shape != (3, 3) or not np.all(np.isfinite(entity.extent)):
            raise ValueError(f"invalid extent at {key}")
        if (
            not np.allclose(entity.extent, entity.extent.T)
            or np.linalg.eigvalsh(entity.extent)[0] <= 0
        ):
            raise ValueError(f"extent must be symmetric positive definite at {key}")
        if entity.kind == "gate" and (
            not np.isfinite(entity.aperture)
            or entity.aperture <= 0
            or not np.isclose(np.linalg.norm(entity.normal), 1.0)
        ):
            raise ValueError(f"invalid aperture or normal at {key}")


class World:
    def __init__(
        self, scenario: str, seed: int, config: WorldConfig = WorldConfig(), n: int | None = None
    ):
        layout, wind, sensors, static = np.random.SeedSequence(seed).spawn(4)
        instance = generate(scenario, np.random.default_rng(layout), config, n)
        self.scenario = scenario
        self.seed = seed
        self._load(instance, config, wind, sensors, static)

    @classmethod
    def from_scene(cls, scene: Scene, seed: int = 0, config: WorldConfig = WorldConfig()) -> Self:
        """Use fixed map objects and constant-velocity ground and intruder tracks."""
        _validate(scene)
        instance = cls.__new__(cls)
        instance.scenario = "custom"
        instance.seed = seed
        scene = deepcopy(scene)
        tracks = {
            k: Track(e.pos, e.vel)
            for k, e in scene.entities.items()
            if e.kind in {"ground", "intruder"}
        }
        _, wind, sensors, static = np.random.SeedSequence(seed).spawn(4)
        instance._load(Scenario(scene, tracks), config, wind, sensors, static)
        return instance

    def _load(
        self,
        instance: Scenario,
        config: WorldConfig,
        wind: np.random.SeedSequence,
        sensors: np.random.SeedSequence,
        static: np.random.SeedSequence,
    ) -> None:
        self.config = config
        self._scene = instance.initial
        self._tracks = instance.tracks
        self._entities = self._scene.entities.copy()
        self.ids = tuple(self._scene.goals)
        self._moving = (*self.ids, *self._tracks)
        self._goals = np.array([self._scene.goals[k] for k in self.ids])
        self._position = np.array([self._entities[k].pos for k in self.ids])
        self._velocity = np.array([self._entities[k].vel for k in self.ids])
        self._thrust = np.array([self._entities[k].acc for k in self.ids], dtype=float)
        self._wind = Wind(np.random.default_rng(wind), len(self.ids), config)
        self._errors = EstimationError(np.random.default_rng(sensors), len(self._moving), config)
        self._contacts = Contacts(self.ids, self._entities, config)
        self._zones = tuple(e for e in self._entities.values() if e.kind == "gust")
        self._zone_inv = tuple(np.linalg.inv(e.extent) for e in self._zones)
        self._measured_map = {}
        mapper = np.random.default_rng(static)
        self._cov = np.eye(3) * config.position_noise**2
        self._vel_cov = np.eye(3) * config.velocity_noise**2
        self._acc_cov = np.eye(3) * config.acceleration_noise**2
        for eid, obj in self._entities.items():
            if eid not in self._moving:
                position = obj.pos + mapper.normal(0.0, config.position_noise, 3)
                self._measured_map[eid] = replace(obj, pos=position, cov=self._cov)
        self.ticks = 0
        self.path_length = 0.0
        self.direct_length = float(np.linalg.norm(self._goals - self._position, axis=1).sum())
        self.passed: dict[str, set[str]] = {uid: set() for uid in self.ids}
        self.collision = False
        self.min_clearance = np.inf
        self.min_signed_clearance = np.inf
        solids = self._solid_positions()
        self._inspect(self._position, solids)
        self._observation: Scene | None = None

    @property
    def time(self) -> float:
        return self._scene.time + self.ticks * self.config.dt

    @property
    def gate_conflicts(self) -> int:
        return self._contacts.gates.conflicts

    @property
    def success(self) -> bool:
        if self.collision or any(
            len(p) < len(self._contacts.gates.ids) for p in self.passed.values()
        ):
            return False
        return bool(
            np.all(
                np.linalg.norm(self._position - self._goals, axis=1) <= self.config.goal_tolerance
            )
        )

    def _solid_positions(self) -> Array:
        return np.array(
            [self._entities[k].pos for k in self._contacts.solids], dtype=float
        ).reshape(-1, 3)

    def _inspect(self, before: Array, solids_before: Array) -> None:
        margin = self._contacts.inspect(
            before, self._position, solids_before, self._solid_positions(), self.passed
        )
        self.min_signed_clearance = min(self.min_signed_clearance, float(margin))
        self.collision |= bool(margin <= 1.0e-10)
        self.clearance = 0.0 if margin <= 1.0e-10 else float(margin)
        self.min_clearance = min(self.min_clearance, self.clearance)

    def _inside(self, positions: Array, zone: Entity, inverse: Array) -> Array:
        delta = positions - zone.pos
        return np.einsum("ij,jk,ik->i", delta, inverse, delta) <= 1.0

    def _relations(self, entities: dict[str, Entity]) -> tuple[Edge, ...]:
        relations = [r for r in self._scene.relations if r[1] not in {"passes-through", "inside"}]
        for uid in self.ids:
            relations.extend(
                (uid, "passes-through", gid)
                for gid in self._contacts.gates.ids
                if gid not in self.passed[uid]
            )
        if self._zones:
            positions = np.array([entities[k].pos for k in self.ids])
            for zone, inv in zip(self._zones, self._zone_inv, strict=True):
                inside = self._inside(positions, entities[zone.id], inv)
                relations.extend((self.ids[i], "inside", zone.id) for i in np.flatnonzero(inside))
        return tuple(dict.fromkeys(relations))

    def _snapshot(self, entities: dict[str, Entity]) -> Scene:
        return Scene(
            self.time,
            entities,
            self._scene.goals.copy(),
            self._relations(entities),
            self._scene.events if not self.ticks else (),
        )

    def truth(self) -> Scene:
        return self._snapshot(self._entities.copy())

    def observe(self) -> Scene:
        if self._observation is not None:
            return self._observation
        positions, velocities = self._errors.read()
        measured = self._measured_map.copy()
        for i, key in enumerate(self._moving):
            obj = self._entities[key]
            measured[key] = replace(
                obj,
                pos=obj.pos + positions[i],
                vel=obj.vel + velocities[i],
                cov=self._cov,
                vel_cov=self._vel_cov,
                acc_cov=self._acc_cov,
                acc=np.zeros(3),
            )
        self._observation = self._snapshot({k: measured[k] for k in self._entities})
        return self._observation

    def step(self, commands: dict[str, Array]) -> None:
        if commands.keys() != self._scene.goals.keys():
            raise ValueError("commands require exactly one acceleration per UAV")
        actions = np.array([commands[k] for k in self.ids], dtype=float)
        if actions.shape != (len(self.ids), 3) or not np.all(np.isfinite(actions)):
            raise ValueError("commands must be finite vectors of length 3")
        before = self._position
        solids_before = self._solid_positions()
        disturbance = self._wind.sample()
        for zone, inverse in zip(self._zones, self._zone_inv, strict=True):
            disturbance[self._inside(before, zone, inverse)] += zone.gust
        self._position, self._velocity, self._thrust = integrate(
            before, self._velocity, self._thrust, actions, disturbance, self.config
        )
        self.ticks += 1
        self.path_length += float(np.linalg.norm(self._position - before, axis=1).sum())
        for i, uid in enumerate(self.ids):
            self._entities[uid] = replace(
                self._entities[uid],
                pos=self._position[i],
                vel=self._velocity[i],
                acc=self._thrust[i] + disturbance[i],
            )
        for key, track in self._tracks.items():
            pos, vel = track.at(self.ticks * self.config.dt)
            self._entities[key] = replace(self._entities[key], pos=pos, vel=vel)
        self._inspect(before, solids_before)
        self._errors.advance()
        self._observation = None
