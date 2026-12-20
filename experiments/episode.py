from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ..cognition import Runtime
from ..config import Config, SCENARIOS, LEARNED, LANGUAGE_BASELINES
from ..control import Controller, FilterResult, barrier_rows
from ..language import SurrogateBackend, TransformersBackend
from ..core import Effective, Scene, Token, Weighted
from ..geometry import Compiler
from ..navigation import Mission
from ..simulation import World
from ..storage import atomic_text, dump_json, read_json, write_json

FIXED = {"building": 1.18, "ground": 1.32, "intruder": 1.45, "gust": 1.36, "uav": 1.1}


@dataclass
class Episode:
    summary: dict
    metadata: dict
    events: list[dict]
    frames: list[dict]
    actions: list[dict]

    def save(self, folder: Path):
        write_json(folder / "metadata.json", self.metadata)
        for name, rows in (
            ("events", self.events),
            ("frames", self.frames),
            ("actions", self.actions),
        ):
            atomic_text(folder / f"{name}.jsonl", "".join(dump_json(row) + "\n" for row in rows))
        write_json(folder / "summary.json", self.summary)

    @classmethod
    def load(cls, folder: Path):
        import json

        def read_lines(name):
            with (folder / f"{name}.jsonl").open(encoding="utf-8") as f:
                return [json.loads(line) for line in f]

        return cls(
            read_json(folder / "summary.json"),
            read_json(folder / "metadata.json"),
            read_lines("events"),
            read_lines("frames"),
            read_lines("actions"),
        )


def _static_policy(scene: Scene, uid: str, policy: Effective):
    buffers = tuple(
        Weighted(Token(e.id, 1, FIXED[e.kind], "iso", "body", 2.0, "soft"))
        for e in scene.entities.values()
        if e.id != uid and e.kind in FIXED
    )
    return replace(policy, buffers=buffers)


def _bypass(ego, u, obstacles, config):
    rows = barrier_rows(ego, obstacles, config)
    return FilterResult(
        u,
        True,
        "Disabled",
        float(rows.residuals(u).min(initial=np.inf)),
        float(rows.h.min(initial=np.inf)),
        float((rows.h_dot + config.alpha1 * rows.h).min(initial=np.inf)),
        len(rows.ids),
        0.0,
        None,
    )


def _frame(world: World, diagnostics: dict):
    truth = world.truth()
    return {
        "t": truth.time,
        "p": {uid: e.pos.tolist() for uid, e in truth.entities.items()},
        "v": {uid: truth.entities[uid].vel.tolist() for uid in truth.goals},
        "clearance": world.clearance,
        "pilots": diagnostics,
        "passed": {k: sorted(v) for k, v in world.passed.items()},
    }


def _meta(world: World, config: Config, scenario: str, seed: int):
    truth = world.truth()
    return {
        "schema": 1,
        "scenario": scenario,
        "seed": seed,
        "config": config.as_dict(),
        "source": "simulation",
        "backend": config.model.backend,
        "factors": config.model.coefficients(),
        "agents": list(truth.goals),
        "goals": truth.goals,
        "entities": {k: asdict(e) for k, e in truth.entities.items()},
    }


def simulate(
    config: Config,
    scenario: str,
    seed: int,
    n: int | None = None,
    *,
    capture: bool = True,
    backend=None,
    learned_policy=None,
    collect_events: bool = False,
    measure: bool = False,
) -> Episode:
    if scenario not in SCENARIOS or seed < 0:
        raise ValueError("Unknown scenario or negative seed")
    config.validate()
    world = World(scenario, seed, config.simulation, n)
    backend = config.model.build() if backend is None else backend
    if isinstance(backend, (SurrogateBackend, TransformersBackend)):
        backend.grammar = config.model.grammar
        backend.salience = config.model.salience
    if config.variant in LANGUAGE_BASELINES:
        from ..baselines import LanguageBaseline

        runtime = LanguageBaseline(config.variant, config.cognition, backend, seed)
    else:
        runtime = Runtime(config.cognition, backend, seed, config.model.calibrator())
    if config.variant in LEARNED and learned_policy is None:
        from ..learned import load_policy

        learned_policy = load_policy(
            config.variant, config.learning.path(config.variant), config.learning.device
        )
    if config.variant not in LEARNED and learned_policy is not None:
        raise ValueError("Learned policy supplied for a planning baseline")
    compiler = Compiler(config.geometry)
    c, e = config.control, config.experiment
    initial = world.observe()
    controllers = {uid: Controller(replace(c, dt=c.dt * e.plan_stride)) for uid in initial.goals}
    mission = Mission(initial, c.zlo, c.zhi)
    snapshots = [_frame(world, {})] if capture else []
    meta = _meta(world, config, scenario, seed) if capture else {}
    actions = []
    clearances = []
    predict_ns = filter_ns = 0
    counts = Counter()
    stats = Counter()
    active = set()
    step_count = int(np.floor(e.seconds / c.dt + 1e-8))
    plans = {}
    last_phase = {}
    for tick in range(step_count):
        scene = initial if tick == 0 else world.observe()
        policy = runtime.tick(scene)
        prepared = compiler.prepare(scene)
        mission.update(scene, policy, world.passed)
        applied = {}
        diagnostics = {}
        contexts = {}
        for uid in controllers:
            directives = policy[uid]
            if config.variant == "mpc_cbf":
                directives = _static_policy(scene, uid, directives)
            check = e.ladder and tick % e.check_stride == 0
            compiled = prepared.compile(uid, directives.buffers, check=check)
            guidance = mission.guide(
                uid, scene, directives, compiled.filter_obstacles, compiled.no_go
            )
            if config.variant == "llm_waypoints":
                guidance = runtime.make_reference(uid, scene, guidance, directives)
            contexts[uid] = (directives, compiled, guidance, check)
        predictions = None
        if learned_policy is not None:
            start = perf_counter_ns() if measure else 0
            predictions = learned_policy.act(
                scene, {k: ctx[2].target for k, ctx in contexts.items()}
            )
            if measure:
                predict_ns += perf_counter_ns() - start
        for uid, controller in controllers.items():
            ego = scene.entities[uid]
            directives, compiled, guidance, check = contexts[uid]
            if predictions is None and (
                tick % e.plan_stride == 0 or last_phase.get(uid) != guidance.phase
            ):
                start = perf_counter_ns() if measure else 0
                plans[uid] = controller.plan(
                    ego,
                    guidance.target,
                    compiled.obstacles,
                    directives.speed_cap,
                    directives.alt_floor,
                )
                if measure:
                    predict_ns += perf_counter_ns() - start
                counts["plans"] += 1
                counts["plan_failures"] += int(not plans[uid].feasible)
                counts["cap_recoveries"] += int(
                    plans[uid].feasible and not plans[uid].strict_feasible
                )
                last_phase[uid] = guidance.phase
            plan = plans.get(uid)
            raw = predictions[uid] if predictions is not None else plan.u
            start = perf_counter_ns() if measure else 0
            result = (
                controller.filter(ego, raw, compiled.filter_obstacles)
                if e.filter
                else _bypass(ego, raw, compiled.filter_obstacles, c)
            )
            if measure:
                filter_ns += perf_counter_ns() - start
            applied[uid] = result.u
            counts["agent_steps"] += 1
            counts["no_go"] += int(compiled.no_go)
            counts["ladder_steps"] += compiled.reductions if check else 0
            counts["infeasible_filters"] += int(not result.feasible)
            counts["corrections"] += int(result.correction > 1e-5)
            counts["barrier_residual_failures"] += int(result.min_residual < -c.tolerance)
            counts["initial_barrier_failures"] += int(
                tick == 0 and min(result.min_h, result.min_psi) < -1e-7
            )
            if result.min_h < -1e-7:
                counts["floor_violation_ticks"] += 1
                counts["fv"] += int(uid not in active)
                active.add(uid)
            else:
                active.discard(uid)
            stats[guidance.phase] += 1
            if capture:
                diagnostics[uid] = {
                    "phase": guidance.phase,
                    "target": guidance.target,
                    "gate": guidance.gate,
                    "speed_cap": directives.speed_cap,
                    "alt_floor": directives.alt_floor,
                    "buffer_count": len(compiled.obstacles),
                    "reduced": compiled.reductions,
                    "no_go": compiled.no_go,
                    "plan": plan.status if plan is not None else config.variant,
                    "filter": result.status,
                    "h": result.min_h,
                    "psi": result.min_psi,
                    "residual": result.min_residual,
                    "correction": result.correction,
                    "limiting_id": result.limiting_id,
                    "max_slack": plan.max_slack if plan is not None else None,
                    "u_plan": raw.tolist(),
                    "u": result.u.tolist(),
                }
        world.step(applied)
        if collect_events:
            clearances.append(world.clearance)
        done = world.success or world.collision or tick + 1 == step_count
        if capture:
            actions.append({"tick": tick, "u": {k: v.tolist() for k, v in applied.items()}})
            if (tick + 1) % e.trace_stride == 0 or done:
                snapshots.append(_frame(world, diagnostics))
        if done:
            break
    if capture:
        meta["phase_steps"] = dict(stats)
    summary = {
        "scenario": scenario,
        "seed": seed,
        "n": len(controllers),
        "variant": config.variant,
        "fault": config.cognition.fault,
        "backend": config.model.backend,
        "steps": tick + 1,
        "outcome": "collision" if world.collision else "success" if world.success else "timeout",
        "success": bool(world.success),
        "collision": bool(world.collision),
        "duration": world.time,
        "goal_time": world.time if world.success else None,
        "dmin": world.min_clearance,
        "path_length": world.path_length,
        "direct_length": world.direct_length,
        "pi": 100 * (world.path_length / world.direct_length - 1) if world.success else None,
        "gate_passes": sum(map(len, world.passed.values())),
        "gate_conflicts": world.gate_conflicts,
        **{
            name: counts[name]
            for name in (
                "plans",
                "plan_failures",
                "cap_recoveries",
                "agent_steps",
                "no_go",
                "ladder_steps",
                "infeasible_filters",
                "corrections",
                "initial_barrier_failures",
                "barrier_residual_failures",
                "fv",
                "floor_violation_ticks",
            )
        },
        **runtime.metrics(),
    }
    if not summary["resolved_calls"]:
        summary["dmr"] = None
    if measure:
        evaluations = counts["agent_steps"] if learned_policy is not None else counts["plans"]
        summary["plan_ms"] = predict_ns / (1e6 * evaluations)
        summary["filter_ms"] = filter_ns / (1e6 * counts["agent_steps"]) if e.filter else None
    log = list(runtime.log) if capture or collect_events else []
    if collect_events:
        for event in log:
            if event["type"] == "event":
                start_tick = round(event["time"] / c.dt)
                window = clearances[start_tick : start_tick + round(3.0 / c.dt)]
                event["dmin_m"] = min(window, default=None)
    return Episode(summary, meta, log, snapshots, actions)
