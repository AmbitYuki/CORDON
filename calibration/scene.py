from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import floor, isfinite

import numpy as np

from cordon.control import ControlConfig, Controller
from cordon.core import CLASSES, LATTICE, Edge, Effective, Proposal, Scene, Token, Weighted
from cordon.geometry import Compiler, GeometryConfig
from cordon.navigation import Mission
from cordon.simulation import World, WorldConfig
from .records import Record
from .search import lattice_search


@dataclass(frozen=True, slots=True)
class TrialReport:
    clearance: float
    ticks: int
    collision: bool
    success: bool
    failed_plans: int
    failed_filters: int
    no_go: int


@dataclass(frozen=True, slots=True)
class SceneOracle:
    """Label one token by rerunning a fixed three-dimensional encounter from its initial state."""

    initial: Scene
    proposal: Proposal
    duration: float = 4.0
    simulation: WorldConfig = field(default_factory=WorldConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    fixed: tuple[Token, ...] = ()
    precedence: tuple[Edge, ...] = ()
    use_filter: bool = False
    check_reachability: bool = False

    def __post_init__(self) -> None:
        c, g, w = self.control, self.geometry, self.simulation
        if (c.dt, c.amax, c.vmax) != (w.dt, w.amax, w.vmax):
            raise ValueError("control and simulation platforms disagree")
        if (g.step, g.horizon, g.radius, g.tube) != (c.step, c.horizon, w.radius, w.gate_tube):
            raise ValueError("geometry and dynamics must use matching platforms and horizons")
        if not isfinite(self.duration) or self.duration < w.dt:
            raise ValueError("duration must cover at least one tick")
        entity_id = self.proposal.token.id
        targets = set(self.initial.entities)
        if entity_id not in targets:
            raise ValueError("proposal refers to an unknown entity")
        if any(t.id not in targets or t.id == entity_id for t in self.fixed):
            raise ValueError("fixed buffers must refer to other known entities")
        if len(self.initial.goals) < 2 and not any(
            e.kind in {"gate", "building", "ground", "intruder"}
            for e in self.initial.entities.values()
        ):
            raise ValueError("a clearance audit needs at least one physical contact pair")

    def run(self, magnitude: float, seed: int) -> TrialReport:
        if magnitude not in LATTICE:
            raise ValueError("magnitude must be on the lattice")
        c = self.control
        world = World.from_scene(self.initial, seed, self.simulation)
        mission = Mission(world.observe(), c.zlo, c.zhi)
        controllers = {uid: Controller(c) for uid in self.initial.goals}
        candidate = replace(self.proposal.token, mag=magnitude)
        buffers = tuple(Weighted(t) for t in (*self.fixed, candidate))
        policy = Effective(buffers, c.vmax, c.zlo, self.precedence)
        policies = {uid: policy for uid in controllers}
        compiler = Compiler(self.geometry)
        failed_plans = failed_filters = no_go = 0
        for _ in range(floor(self.duration / c.dt + 1e-9)):
            if world.success or world.collision:
                break
            scene = world.observe()
            mission.update(scene, policies, world.passed)
            prepared = compiler.prepare(scene)
            commands = {}
            for uid, controller in controllers.items():
                ego = scene.entities[uid]
                compiled = prepared.compile(uid, buffers, check=self.check_reachability)
                no_go += int(compiled.no_go)
                obstacles = compiled.obstacles
                guide = mission.guide(uid, scene, policy, obstacles, compiled.no_go)
                plan = controller.plan(ego, guide.target, obstacles, c.vmax, c.zlo)
                failed_plans += int(not plan.feasible)
                u = plan.u
                if self.use_filter:
                    filtered = controller.filter(ego, u, obstacles)
                    failed_filters += int(not filtered.feasible)
                    u = filtered.u
                commands[uid] = u
            world.step(commands)
        margin = float(world.min_signed_clearance)
        if world.collision:
            margin = min(margin, -1e-10)
        return TrialReport(
            margin,
            world.ticks,
            world.collision,
            world.success,
            failed_plans,
            failed_filters,
            no_go,
        )

    def __call__(self, magnitude: float, seed: int) -> float:
        return self.run(magnitude, seed).clearance

    def record(
        self, seed: int, index: int = 0, rollouts: int = 10, *, exhaustive: bool = False
    ) -> Record:
        kind = self.initial.entities[self.proposal.token.id].kind
        stream = np.random.SeedSequence([seed, CLASSES.index(kind), index, 2])
        search_seed = int(stream.generate_state(1, dtype=np.uint64)[0])
        search = lattice_search(self, search_seed, rollouts, exhaustive=exhaustive)
        return Record(
            kind, seed, index, self.proposal, search.oracle, rollouts, search.trials, "scene3d"
        )
