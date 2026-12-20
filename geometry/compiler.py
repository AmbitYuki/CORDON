from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from math import ceil, isfinite, isnan
from typing import NamedTuple

import numpy as np

from ..core import Array, Entity, Obstacle, Scene, Token, Weighted
from .config import GeometryConfig
from .ellipsoids import PROFILES, Majorant, floor_series, gate_centers, multipliers
from .occupancy import VoxelGraph
from .snapshot import FrozenGeometry, FrozenWeighted


class RecordKey(NamedTuple):
    tier: int
    id: str
    kind: str
    mode: str
    shape: str
    frame: str
    mag: float
    snapshot: FrozenGeometry | None = None

    def sort_key(self) -> tuple:
        return self[:-1], self.snapshot is not None, self.snapshot


@dataclass(frozen=True, slots=True)
class Compilation:
    obstacles: tuple[Obstacle, ...]
    no_go: bool
    reductions: int
    checked: bool
    filter_obstacles: tuple[Obstacle, ...] = ()


@dataclass(slots=True)
class _Decision:
    no_go: bool = False
    lowered: dict[RecordKey, int] = field(default_factory=dict)


def _obstacle(
    entity: Entity,
    matrices: Array,
    *,
    name: str | None = None,
    pos: Array | None = None,
    floor: bool = True,
    hard: bool = True,
    tier: int = 0,
) -> Obstacle:
    return Obstacle(
        name if name is not None else entity.id,
        entity.kind,
        entity.pos if pos is None else pos,
        entity.vel,
        entity.acc,
        matrices[0],
        floor,
        hard,
        tier,
        matrices[1:] if len(matrices) > 1 else None,
    )


@dataclass(slots=True)
class _Expansion:
    key: RecordKey
    entity: Entity
    floor: Array
    frame: Majorant
    mu: Array
    weight: float
    decrement: float
    limit: int
    cache: dict[int, Obstacle] = field(default_factory=dict)

    def at(self, step: int) -> Obstacle:
        if step >= self.limit:
            raise ValueError("the last reduction removes the extra constraint")
        if step not in self.cache:
            mu = (
                np.maximum(np.minimum(1.0, self.mu), self.mu - step * self.decrement)
                if step
                else self.mu
            )
            matrices = self.frame.expand(mu)
            if self.weight < 1.0:
                matrices = self.floor + self.weight * (matrices - self.floor)
            self.cache[step] = _obstacle(
                self.entity,
                matrices,
                floor=False,
                hard=self.key.mode == "hard",
                tier=self.key.tier,
            )
        return self.cache[step]


def _dominates(a: Obstacle, b: Obstacle) -> bool:
    if a.pos is not b.pos and not np.array_equal(a.pos, b.pos):
        return False
    if a.vel is not b.vel and not np.array_equal(a.vel, b.vel):
        return False
    if not a.hard and (b.hard or a.tier < b.tier):
        return False
    if np.linalg.eigvalsh(a.q - b.q)[0] < -1e-11:
        return False
    if a.future_q is None and b.future_q is None:
        return True
    qa = a.q if a.future_q is None else a.future_q
    qb = b.q if b.future_q is None else b.future_q
    return bool(np.linalg.eigvalsh(qa - qb).min() >= -1e-11)


def _prune(extras: Iterable[Obstacle]) -> tuple[Obstacle, ...]:
    groups: dict[str, list[Obstacle]] = {}
    for candidate in extras:
        kept = groups.setdefault(candidate.id, [])
        if any(_dominates(o, candidate) for o in kept):
            continue
        kept[:] = [o for o in kept if not _dominates(candidate, o)]
        kept.append(candidate)
    return tuple(o for group in groups.values() for o in group)


def _ladder(graph: VoxelGraph, soft: list[_Expansion]) -> _Decision:
    """Find the first feasible state along the tier-ordered 0.1-step path."""
    total = sum(x.limit for x in soft)

    def evaluate(steps: int) -> _Decision:
        present: list[Obstacle] = []
        lowered: dict[RecordKey, int] = {}
        for x in soft:
            count = min(x.limit, steps)
            steps -= count
            if count:
                lowered[x.key] = count
            if count < x.limit:
                present.append(x.at(count))
        return _Decision(not graph.reachable(present), lowered)

    first = evaluate(0)
    if not first.no_go or not total:
        return first
    last = evaluate(total)
    if last.no_go:
        return last
    left, right = 0, total
    while right - left > 1:
        mid = (left + right) // 2
        candidate = evaluate(mid)
        if candidate.no_go:
            left = mid
        else:
            right, last = mid, candidate
    return last


class Compiler:
    """One compiler per episode. Physical geometry is shared across UAVs."""

    def __init__(self, config: GeometryConfig | None = None) -> None:
        config = config or GeometryConfig()
        self.config = config
        self._shapes: dict[tuple[object, ...], Array] = {}
        self._previous: dict[str, _Decision] = {}
        self._times = np.arange(config.horizon + 1) * config.step

    def reset(self) -> None:
        self._previous.clear()
        self._shapes.clear()

    def prepare(self, scene: Scene, virtuals: Iterable[Entity] = ()) -> Prepared:
        return Prepared(scene, self.config, self._times, self._previous, virtuals, self._shapes)


class Prepared:
    def __init__(
        self,
        scene: Scene,
        config: GeometryConfig,
        times: Array,
        previous: dict[str, _Decision],
        virtuals: Iterable[Entity],
        shapes: dict[tuple[object, ...], Array],
    ) -> None:
        self.scene = scene
        self.config = config
        self._previous = previous
        self._floors: dict[str, Array] = {}
        self._frames: dict[tuple[str, str, FrozenGeometry | None], Majorant] = {}
        self._expansions: dict[tuple[RecordKey, float], _Expansion] = {}
        unique: dict[tuple[object, ...], Array] = {}

        def matrices(e: Entity) -> Array:
            key = (
                e.aperture if e.kind == "gate" else None,
                *(
                    (q.shape, q.dtype.str, q.tobytes())
                    for q in (e.extent, e.cov, e.vel_cov, e.acc_cov)
                ),
            )
            if key not in unique:
                if key in shapes:
                    unique[key] = shapes[key]
                else:
                    dynamic = np.any(e.vel_cov) or np.any(e.acc_cov)
                    unique[key] = floor_series(e, config, times if dynamic else times[:1])
                    unique[key].setflags(write=False)
            return unique[key]

        floors: list[Obstacle] = []
        names = set(scene.entities)
        for uid, e in sorted(scene.entities.items()):
            if uid != e.id:
                raise ValueError("scene identifiers and entity keys disagree")
            q = matrices(e)
            self._floors[uid] = q
            if e.kind == "gate":
                for j, pos in enumerate(gate_centers(e, config)):
                    name = f"{e.id}#{j}"
                    if name in names:
                        raise ValueError("gate bead identifier conflict")
                    names.add(name)
                    floors.append(_obstacle(e, q, name=name, pos=pos))
            else:
                floors.append(_obstacle(e, q))
        self.floors = tuple(floors)
        virtual: list[Obstacle] = []
        for e in virtuals:
            if len(virtual) >= config.max_virtuals:
                break
            if e.id in names or e.kind in ("gate", "uav"):
                continue
            q = matrices(e)
            virtual.append(_obstacle(e, q, floor=False))
            names.add(e.id)
        self.virtuals = tuple(virtual)
        shapes.clear()
        shapes.update(unique)

    def _expand(self, key: RecordKey, token: Token, weight: float) -> _Expansion:
        signature = (key, weight)
        if signature in self._expansions:
            return self._expansions[signature]
        entity = self.scene.entities[token.id]
        floor = self._floors[entity.id]
        if key.snapshot is not None:
            entity = key.snapshot.restore(entity)
            floor = floor_series(entity, self.config, np.zeros(1))
        if not self.config.dominance:
            floor = entity.extent[None, ...]
        basis_key = (entity.id, token.frame, key.snapshot)
        if basis_key not in self._frames:
            self._frames[basis_key] = Majorant.build(entity, floor, token.frame, self.config)
        if key.snapshot is not None:
            entity = replace(entity, vel=np.zeros(3))
        mu = multipliers(token, self.config.cap_for(entity.kind), dominance=self.config.dominance)
        step = self.config.decrement
        limit = max(1, ceil((float(mu.max()) - 1.0) / step - 1e-11))
        expansion = _Expansion(key, entity, floor, self._frames[basis_key], mu, weight, step, limit)
        self._expansions[signature] = expansion
        return expansion

    def _collect(self, uid: str, buffers: tuple[Weighted, ...]) -> list[_Expansion]:
        unique: dict[RecordKey, Weighted] = {}
        for weighted in buffers:
            token = weighted.token
            entity = self.scene.entities.get(token.id)
            if (
                entity is None
                or entity.kind == "gate"
                or token.id == uid
                or token.mode not in ("hard", "soft")
                or token.frame not in ("body", "heading")
                or token.shape not in PROFILES
                or token.tier not in range(4)
                or isnan(token.mag)
                or not isfinite(weighted.weight)
                or weighted.weight <= 0
            ):
                continue
            key = RecordKey(
                token.tier,
                token.id,
                entity.kind,
                token.mode,
                token.shape,
                token.frame,
                token.mag,
                weighted.snapshot if isinstance(weighted, FrozenWeighted) else None,
            )
            if key not in unique or weighted.weight > unique[key].weight:
                unique[key] = weighted
        expansions = []
        for key in sorted(unique, key=RecordKey.sort_key):
            weighted = unique[key]
            x = self._expand(key, weighted.token, min(weighted.weight, 1.0))
            if (
                self.config.dominance
                and key.snapshot is None
                and x.mu.max() <= 1.0
                and np.abs(x.frame.expand(x.mu) - x.floor).max() <= 1e-11
            ):
                continue
            expansions.append(x)
        return expansions

    def compile(self, uid: str, buffers: tuple[Weighted, ...], check: bool = True) -> Compilation:
        ego = self.scene.entities[uid]
        if ego.kind != "uav":
            raise ValueError("compiler needs a UAV as observer")
        floors = tuple(o for o in self.floors if o.id != uid)
        candidates = self._collect(uid, buffers)
        fixed = floors + self.virtuals
        if not self.config.dominance:
            covered = {x.key.id for x in candidates}
            fixed = tuple(o for o in floors if o.id not in covered) + self.virtuals
        hard = tuple(x.at(0) for x in candidates if x.key.mode == "hard")
        soft = [x for x in candidates if x.key.mode == "soft"]
        if check:
            graph = VoxelGraph(ego.pos, self.scene.goals[uid], fixed + hard, self.config)
            decision = _ladder(graph, soft)
            self._previous[uid] = decision
        else:
            decision = self._previous.get(uid, _Decision())
        extras = list(hard)
        applied = 0
        for x in soft:
            step = min(x.limit, decision.lowered.get(x.key, 0))
            applied += step
            if step < x.limit:
                extras.append(x.at(step))
        return Compilation(fixed + _prune(extras), decision.no_go, applied, check, floors)
