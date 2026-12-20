from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import floor, isfinite
from random import Random
from statistics import fmean

import numpy as np

from ..cognition.detector import Detector, Incident, deadline
from ..cognition.faults import Links
from ..cognition.inference import Generation
from ..cognition.profiles import RuntimeConfig
from ..core import Effective, Event, Scene
from ..language import SurrogateBackend
from ..navigation import Guidance
from .contracts import BASELINE_PROFILES, Decision, Request, next_gate, parse, request
from .offline import generate

_EPS = 1e-10


@dataclass(frozen=True, slots=True)
class _Observation:
    id: int
    event: Event
    raised: float
    due: float


@dataclass(frozen=True, slots=True)
class _Call:
    id: int
    started: float
    finish: float
    deadline: float
    req: Request
    events: tuple[_Observation, ...]
    fault: str


@dataclass(slots=True)
class _Plan:
    policy: Effective
    expires: float
    gate: str | None
    cursor: int = 0


class LanguageBaseline:
    """Serial supervisors or independent per-vehicle workers on a simulation clock."""

    def __init__(self, variant: str, config: RuntimeConfig, backend, seed: int):
        if variant not in BASELINE_PROFILES:
            raise ValueError(f"unknown language baseline {variant!r}")
        self.variant, self.config, self.backend = variant, config, backend
        self.profile = BASELINE_PROFILES[variant]
        self._local = variant == "llm2swarm"
        self._offline = isinstance(backend, SurrogateBackend)
        if not self._offline and not callable(getattr(backend, "complete_json", None)):
            raise TypeError("language baselines require complete_json or SurrogateBackend")
        self.endpoint = "local" if self._local else "deliberative"
        models = getattr(backend, "models", None)
        if self._local and models is not None and "local" not in models and "onboard" in models:
            self.endpoint = "onboard"
        if models is not None and self.endpoint not in models:
            raise ValueError(f"no model configured for {self.endpoint}")
        self.log: list[dict] = []
        self._last: float | None = None
        self._count = 0
        self._detector = Detector(config)
        self._links = Links(config, seed)
        self._connected: dict[str, bool] = {}
        self._noise = Random(f"service/{seed}")
        self._faults = Random(f"faults/{seed}")
        self._busy: dict[str | None, _Call] = {}
        self._next: dict[str | None, float] = {}
        self._waiting: dict[int, _Observation] = {}
        self._unresolved: dict[int, _Observation] = {}
        self._plans: dict[str, _Plan] = {}
        self._base = Effective((), config.vmax, config.zlo)

    def _record(self, category: str, time: float, **fields) -> None:
        self.log.append({"type": category, "time": float(time), **fields})

    def set_link(self, uid: str, connected: bool | None) -> None:
        self._links.set_link(uid, connected)

    def _links_at(self, scene: Scene) -> set[str]:
        lost = set()
        for uid in sorted(scene.goals):
            online = self._links.connected(uid, scene.time)
            if online != self._connected.get(uid, True):
                self._record("link", scene.time, subject=uid, connected=online)
                if not online:
                    lost.add(uid)
            self._connected[uid] = online
        return lost

    def _event(self, scene: Scene, incident: Incident) -> None:
        e = incident.event
        now = scene.time
        due = now + deadline(e, self.config)
        worker = e.subject if self._local else None
        busy = self._busy.get(worker)
        ready = max(now, busy.finish if busy else now)
        if self.variant == "uavgent":
            ready = max(ready, self._next.get(worker, now))
        endpoint = self.endpoint if self._local or self._connected[e.subject] else None
        self._record(
            "event",
            now,
            event_id=incident.id,
            deadline=due,
            endpoint=endpoint,
            entity_class=scene.entities[e.object].kind,
            queue=ready - now,
            **asdict(e),
        )
        if endpoint:
            item = _Observation(incident.id, e, now, due)
            self._waiting[item.id] = self._unresolved[item.id] = item

    def _schedule(self, scene: Scene, worker: str | None, recipients: tuple[str, ...]) -> None:
        cfg = self.config
        now = scene.time
        ready = now + _EPS >= self._next.get(worker, 0.0)
        if self.variant == "uavgent":
            if not ready:
                return
            self._next[worker] = (floor((now + _EPS) / cfg.period) + 1) * cfg.period
        if worker in self._busy or not recipients:
            return
        events = tuple(o for o in self._waiting.values() if o.event.subject in recipients)
        if not ready and not events:
            return
        for item in events:
            del self._waiting[item.id]
        if self._local:
            self._next[worker] = now + cfg.period
        profile = self.profile
        due = min(
            (o.due for o in events),
            default=now + (cfg.period if self.variant == "uavgent" else profile.p95),
        )
        fault = cfg.fault
        if fault in ("none", "outage") or self._faults.random() >= cfg.fault_rate:
            fault = "none"
        duration = profile.median
        if cfg.jitter:
            duration = max(0.01, self._noise.gauss(profile.median, profile.sigma))
        if fault == "latency":
            duration *= 5
        observed = replace(
            scene, events=tuple(dict.fromkeys((*scene.events, *(o.event for o in events))))
        )
        req = request(
            self.variant,
            observed,
            recipients,
            cfg,
            getattr(self.backend, "top_m", 8),
            inject=fault == "inject",
        )
        self._count += 1
        call = _Call(self._count, now, now + duration, due, req, events, fault)
        self._busy[worker] = call
        self._record(
            "dispatch",
            now,
            job_id=call.id,
            event_id=None,
            event_ids=[o.id for o in events],
            endpoint=self.endpoint,
            variant=self.variant,
            recipients=recipients,
            deadline=due,
            fault=fault,
            median=profile.median,
            sigma=profile.sigma,
            tokens_in=profile.prompt,
            tokens_out=profile.completion,
            offline=self._offline,
        )
        if fault != "none":
            self._record("fault", now, job_id=call.id, fault=fault)

    def _infer(self, call: _Call, trace: dict) -> Decision:
        req = call.req
        if self._offline:
            raw = generate(req)
            trace["decoding"] = "surrogate"
        else:
            raw = self.backend.complete_json(
                req.system, req.user, self.endpoint, max_new_tokens=req.max_new_tokens
            )
            audit = getattr(self.backend, "last_audit", None)
            if audit is not None:
                trace.update(
                    prompt_tokens=getattr(audit, "prompt_tokens", None),
                    output_tokens=getattr(audit, "output_tokens", None),
                    inference_ms=getattr(audit, "latency_ms", None),
                    load_ms=getattr(audit, "load_ms", None),
                    evaluations=getattr(audit, "evaluations", None),
                    decoding=getattr(audit, "decoding", "greedy"),
                    model_name=getattr(audit, "model_name", None),
                    quantized=getattr(audit, "quantized", None),
                )
        trace["attempts"] = 1
        if call.fault == "corrupt":
            raw = '{"invalid_entity":"__unknown__"}'
        decision = parse(raw, req, self.config)
        if call.fault != "shrink":
            return decision
        if self.variant == "llm_waypoints":
            return Decision(
                {u: replace(p, route=p.route[-1:]) for u, p in decision.policies.items()}
            )
        if self.variant == "semfilter_llm":
            return Decision(
                {
                    u: replace(
                        p,
                        buffers=tuple(
                            replace(w, token=replace(w.token, mag=1.0)) for w in p.buffers
                        ),
                    )
                    for u, p in decision.policies.items()
                }
            )
        return Decision({u: self._base for u in decision.policies}, "GO" if self._local else None)

    def _resolve(self, at: float, item: _Observation, missed: bool) -> None:
        if self._unresolved.pop(item.id, None) is not None:
            self._record("event_result", at, event_id=item.id, missed=missed)

    def _publish(self, scene: Scene, call: _Call, decision: Decision, current: list[str]) -> dict:
        expires = call.finish + max(self.config.period, self.profile.p95)
        applied = {}
        for uid in current:
            policy = decision.policies[uid]
            target = call.req.payload["vehicles"][uid]
            if policy.route and target["gate"] != next_gate(scene, uid):
                continue
            policy = replace(
                policy, buffers=tuple(w for w in policy.buffers if w.token.id in scene.entities)
            )
            self._plans[uid] = _Plan(policy, expires, target["gate"])
            applied[uid] = policy
        return applied

    def _match(self, scene: Scene, call: _Call, applied: dict[str, Effective]) -> None:
        for item in call.events:
            policy = applied.get(item.event.subject)
            self._resolve(call.finish, item, policy is None or call.finish > item.due + _EPS)
            if policy is None:
                continue
            if (
                policy.speed_cap < self.config.vmax
                or policy.alt_floor > self.config.zlo
                or len(policy.route) > 1
                or any(w.token.id == item.event.object and w.token.mag > 1 for w in policy.buffers)
            ):
                self._record(
                    "protection",
                    call.finish,
                    event_id=item.id,
                    job_id=call.id,
                    source=self.variant,
                    latency=call.finish - item.raised,
                    read_at=scene.time,
                )

    def _reply(self, scene: Scene, call: _Call) -> None:
        recipients = call.req.payload["vehicles"]
        current = [
            u for u in recipients if u in scene.goals and (self._local or self._connected[u])
        ]
        trace = Generation(None, None).telemetry()
        applied: dict[str, Effective] = {}
        reason = None
        action = None
        if not current:
            reason = "recipient_unavailable"
        else:
            try:
                decision = self._infer(call, trace)
            except ValueError as exc:
                if not trace["attempts"]:
                    raise
                reason = "invalid_reply"
                trace["invalid_outputs"] = 1
                trace["detail"] = str(exc)[:200]
            except TimeoutError:
                reason = "timeout"
            else:
                action = decision.action
                applied = self._publish(scene, call, decision, current)
                if not applied:
                    reason = "stale_target"
        if reason:
            self._record("reject", call.finish, job_id=call.id, event_id=None, reason=reason)
        self._match(scene, call, applied)
        buffers = {
            w.token: {**asdict(w.token), "raw_mag": w.token.mag}
            for p in applied.values()
            for w in p.buffers
        }
        self._record(
            "reply",
            call.finish,
            job_id=call.id,
            event_id=None,
            endpoint=self.endpoint,
            event_ids=[o.id for o in call.events],
            deadline=call.deadline,
            latency=call.finish - call.started,
            missed=call.finish > call.deadline + _EPS,
            accepted=bool(applied),
            reason=reason,
            buffers=list(buffers.values()),
            action=action,
            recipients=list(applied),
            unavailable=[u for u in recipients if u not in current],
            commands={
                u: {"speed_cap": p.speed_cap, "alt_floor": p.alt_floor, "route": p.route}
                for u, p in applied.items()
            },
            read_at=scene.time,
            **trace,
        )

    def _read(self, scene: Scene) -> dict[str, Effective]:
        policies = {}
        for uid in scene.goals:
            plan = self._plans.get(uid)
            if (
                plan is None
                or scene.time >= plan.expires
                or (plan.policy.route and plan.gate != next_gate(scene, uid))
            ):
                self._plans.pop(uid, None)
                policies[uid] = self._base
                continue
            policy = plan.policy
            if any(w.token.id not in scene.entities for w in policy.buffers):
                policy = replace(
                    policy, buffers=tuple(w for w in policy.buffers if w.token.id in scene.entities)
                )
                plan.policy = policy
            policies[uid] = policy
        return policies

    def tick(self, scene: Scene) -> dict[str, Effective]:
        now = scene.time
        if not isfinite(now) or now < 0 or self._last is not None and now < self._last:
            raise ValueError("expected a finite, nondecreasing simulation clock")
        if self._last == now:
            return self._read(scene)
        self._last = now
        lost = self._links_at(scene)
        ready = sorted(
            ((key, job) for key, job in self._busy.items() if job.finish <= now + _EPS),
            key=lambda pair: (pair[1].finish, pair[1].id),
        )
        for key, call in ready:
            del self._busy[key]
            self._reply(scene, call)
        fresh, _ = self._detector.update(scene, lost)
        for incident in fresh:
            self._event(scene, incident)
        if self._local:
            for uid in sorted(scene.goals):
                self._schedule(scene, uid, (uid,))
        else:
            self._schedule(scene, None, tuple(u for u in sorted(scene.goals) if self._connected[u]))
        for item in tuple(self._unresolved.values()):
            if now >= item.due:
                self._resolve(now, item, True)
        for item in tuple(self._waiting.values()):
            if now - item.raised > self.config.trigger and item.id not in self._unresolved:
                del self._waiting[item.id]
        return self._read(scene)

    def make_reference(
        self, uid: str, scene: Scene, guidance: Guidance, policy: Effective
    ) -> Guidance:
        """Keep mission interlocks and replace free-flight targets by waypoint execution."""
        if self.variant != "llm_waypoints" or guidance.phase in (
            "no_go",
            "standby",
            "queue",
            "transit",
            "exit",
        ):
            return guidance
        plan = self._plans.get(uid)
        pos = scene.entities[uid].pos
        if not policy.route or plan is None or plan.gate != guidance.gate:
            return Guidance(pos.copy(), "await_waypoints", guidance.gate)
        route = policy.route
        while plan.cursor + 1 < len(route):
            p = np.asarray(route[plan.cursor])
            delta = p - pos
            if np.linalg.norm(delta) > 0.5 and delta @ (np.asarray(route[plan.cursor + 1]) - p) > 0:
                break
            plan.cursor += 1
        target = np.asarray(route[plan.cursor])
        if guidance.phase == "align":
            gate = scene.entities[guidance.gate]
            if (target - gate.pos) @ gate.normal > -0.75 or plan.cursor == len(route) - 1:
                target = gate.pos - 1.65 * gate.normal
            return Guidance(target, "align", guidance.gate)
        return Guidance(target, "waypoint" if plan.cursor < len(route) - 1 else "land")

    def metrics(self) -> dict[str, float | int | None]:
        events = [x for x in self.log if x["type"] == "event"]
        outcomes = [x["missed"] for x in self.log if x["type"] == "event_result"]
        protected = [x["latency"] * 1000 for x in self.log if x["type"] == "protection"]
        replies = [x for x in self.log if x["type"] == "reply"]
        invalid = sum(r["invalid_outputs"] for r in replies)
        generated = sum(r["attempts"] for r in replies)
        return {
            "calls": self._count,
            "events": len(events),
            "misses": sum(outcomes),
            "event_calls": sum(e["endpoint"] is not None for e in events),
            "resolved_calls": len(outcomes),
            "dmr": sum(outcomes) / len(outcomes) if outcomes else 0.0,
            "mean_protection_ms": fmean(protected) if protected else None,
            "mean_model_ms": fmean(protected) if protected else None,
            "unprotected": len(events) - len(protected),
            "invalid_replies": invalid,
            "invalid_rate": invalid / generated if generated else 0.0,
            "late_replies": sum(r["missed"] for r in replies),
            "dropped_replies": sum(
                r["reason"] in ("recipient_unavailable", "timeout", "stale_target") for r in replies
            ),
            "unavailable_recipients": sum(len(r["unavailable"]) for r in replies),
            "generated_replies": generated,
            "pending_calls": len(self._busy),
        }
