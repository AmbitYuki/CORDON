from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import asdict, replace
from math import floor, isfinite
from random import Random
from statistics import fmean
from typing import Any

from cordon.core import Effective, Event, Proposal, Scene, Token
from cordon.language import Backend

from .authority import Directive, DirectiveSet, issue
from .detector import Detector, Incident, deadline, hedge_directive
from .faults import Links
from .inference import Generation, generate, global_lengths
from .profiles import PROFILES, Choice, RuntimeConfig, dispatch, estimate
from .scheduler import EarliestDeadlineFirst, Job


class Runtime:
    """A deterministic virtual clock drives concurrent model service and analytic hedges."""

    def __init__(
        self,
        config: RuntimeConfig,
        backend: Backend,
        seed: int,
        transform: Callable[[Proposal, str], Token],
    ):
        self.config = config
        self.backend = backend
        self.transform = transform
        self.log: list[dict[str, Any]] = []
        self.state = DirectiveSet()
        self._service = EarliestDeadlineFirst(config.slots, self._record)
        self._detector = Detector(config)
        self._links = Links(config, seed)
        self._connected: dict[str, bool] = {}
        self._noise = Random(f"service/{seed}")
        self._hedge_noise = Random(f"hedge/{seed}")
        self._faults = Random(f"faults/{seed}")
        self._hedges: list[tuple[float, int, int, Directive]] = []
        self._pending: dict[int, tuple[float, Event]] = {}
        self._protected: set[int] = set()
        self._raised: dict[int, float] = {}
        self._retry: dict[int, Generation] = {}
        self._periodic = 0.0
        self._count = 0
        self._last: float | None = None

    def _record(self, category: str, time: float, **fields: Any) -> None:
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

    def _enqueue(
        self,
        scene: Scene,
        choice: Choice,
        recipients: tuple[str, ...],
        due: float,
        incident: Incident | None,
    ) -> None:
        cfg = self.config
        fault = cfg.fault
        if fault in ("none", "outage") or self._faults.random() >= cfg.fault_rate:
            fault = "none"
        duration = choice.median
        if cfg.jitter:
            duration = max(0.01, self._noise.gauss(duration, choice.sigma))
        if fault == "latency":
            duration *= 5.0
        self._count += 1
        eid = incident.id if incident else None
        job = Job(
            self._count,
            scene,
            incident.event if incident else None,
            eid,
            recipients,
            choice,
            due,
            duration,
            fault,
        )
        self._service.submit(job)
        self._record(
            "dispatch",
            scene.time,
            job_id=job.id,
            event_id=eid,
            deadline=due,
            fault=fault,
            recipients=recipients,
            **asdict(choice),
        )
        if fault != "none":
            self._record("fault", scene.time, job_id=job.id, fault=fault)

    def _hedge(self, scene: Scene, incident: Incident) -> None:
        if not self.config.hedge:
            return
        d = hedge_directive(incident, scene, self.config)
        if self.config.jitter and self.config.hedge_delay:
            sigma = self.config.hedge_delay * ((71.0 / 59.0 - 1.0) / 1.644853626951)
            delay = max(0.0, self._hedge_noise.gauss(self.config.hedge_delay, sigma))
            d = replace(d, issued=scene.time + delay)
        heapq.heappush(self._hedges, (d.issued, incident.id, incident.generation, d))
        incident.generation += 1
        incident.next_renewal = scene.time + 0.5 * self.config.hedge_ttl

    def _route(self, scene: Scene, incident: Incident) -> None:
        cfg = self.config
        event = incident.event
        self._pending[incident.id] = (scene.time, event)
        self._raised[incident.id] = scene.time
        self._hedge(scene, incident)
        available = deadline(event, cfg)
        due = scene.time + available
        kind = scene.entities[event.object].kind
        quick = self._service.waiting_time(due)
        waits = {
            "deliberative": self._service.waiting_time(due, False),
            "remote": quick,
            "onboard": quick,
        }
        lengths = {"deliberative": global_lengths(scene, self.backend)}
        choice = dispatch(kind, available, self._connected[event.subject], waits, cfg, lengths)
        queue = waits[choice.endpoint] if choice else quick
        self._record(
            "event",
            scene.time,
            event_id=incident.id,
            deadline=due,
            endpoint=choice.endpoint if choice else None,
            entity_class=kind,
            queue=queue,
            **asdict(event),
        )
        if choice:
            self._enqueue(scene, choice, (event.subject,), due, incident)

    def _period(self, scene: Scene) -> None:
        cfg = self.config
        if not cfg.deliberation or scene.time + 1e-10 < self._periodic:
            return
        self._periodic = (floor((scene.time + 1e-10) / cfg.period) + 1) * cfg.period
        online = tuple(sorted(u for u in scene.goals if self._connected[u]))
        if online:
            choice = estimate(
                PROFILES[0],
                cfg,
                self._service.waiting_time(self._periodic, False),
                global_lengths(scene, self.backend),
            )
            self._enqueue(scene, choice, online, self._periodic, None)

    def _install(self, scene: Scene, due: float, eid: int, generation: int, d: Directive) -> None:
        if not d.valid(scene, set(scene.relations)):
            self._record("reject", due, event_id=eid, reason="stale_hedge")
            return
        self.state = self.state.extend((d,))
        self._record(
            "renew" if generation else "hedge",
            due,
            event_id=eid,
            latency=due - d.observed,
            speed_cap=d.speed_cap,
            mag=d.tokens[0].mag if d.tokens else 1.0,
            read_at=scene.time,
        )
        if (d.speed_cap is not None and d.speed_cap < self.config.vmax) or any(
            t.mag > 1.0 for t in d.tokens
        ):
            if generation == 0 or eid not in self._protected:
                raised = self._raised[eid]
                self._record(
                    "protection",
                    due,
                    event_id=eid,
                    source="hedge",
                    latency=due - raised,
                    read_at=scene.time,
                )
                self._protected.add(eid)

    def _match(self, at: float, job: Job, items: list[Directive], read_at: float) -> None:
        for eid, (raised, event) in list(self._pending.items()):
            if at < raised or (job.event_id is not None and job.event_id != eid):
                continue
            if job.event_id is None and at - raised > self.config.trigger:
                continue
            if any(
                event.subject in d.recipients
                and (
                    d.speed_cap is not None
                    or any(t.id == event.object for t in d.tokens)
                    or any(e[2] == event.object and event.subject in e[:2] for e in d.precedence)
                )
                for d in items
            ):
                self._record(
                    "protection",
                    at,
                    event_id=eid,
                    job_id=job.id,
                    source=job.choice.endpoint,
                    latency=at - raised,
                    read_at=read_at,
                )
                del self._pending[eid]

    def _reply(self, scene: Scene, at: float, job: Job) -> None:
        endpoint = job.choice.endpoint
        current = tuple(
            u
            for u in job.recipients
            if u in scene.goals and (endpoint == "onboard" or self._connected[u])
        )
        result = self._retry.pop(job.id, None)
        if result is None:
            result = (
                generate(self.backend, job)
                if current
                else Generation(None, "recipient_unavailable")
            )
            if result.attempts > 1:
                self._retry[job.id] = result
                retry_job = replace(job, duration=job.duration * (result.attempts - 1))
                self._service.submit(retry_job, retry=True)
                self._record(
                    "retry",
                    scene.time,
                    job_id=job.id,
                    event_id=job.event_id,
                    endpoint=endpoint,
                    deadline=job.deadline,
                    duration=retry_job.duration,
                )
                return
        rejected = result.rejected if current else "recipient_unavailable"
        reply = result.reply if current else None
        items = []
        raw_mags = {}
        if reply is not None:
            directives = issue(
                reply,
                job.scene,
                job.event,
                endpoint,
                current,
                job.id,
                at,
                self.config,
                self.transform,
            )
            relations = set(scene.relations)
            items = [
                d
                for d in directives
                if d.valid(scene, relations)
                and (not d.route or d.route_valid(scene, self.config.drift_bound))
            ]
            raw_mags = {p.token.id: p.token.mag for p in reply.proposals}
            if not items:
                rejected = "empty_or_stale"
        if items:
            self.state = self.state.extend(items)
            self._match(at, job, items, scene.time)
        if rejected:
            self._record("reject", at, job_id=job.id, event_id=job.event_id, reason=rejected)
        buffers = [
            {
                **asdict(t),
                "raw_mag": raw_mags.get(t.id),
                "mag": float(t.mag) if isfinite(t.mag) else None,
            }
            for d in items
            for t in d.tokens
        ]
        self._record(
            "reply",
            at,
            job_id=job.id,
            event_id=job.event_id,
            endpoint=endpoint,
            deadline=job.deadline,
            latency=at - job.scene.time,
            missed=at > job.deadline + 1e-10,
            accepted=bool(items),
            buffers=buffers,
            action=reply.action if reply else None,
            **result.telemetry(),
            read_at=scene.time,
        )

    def tick(self, scene: Scene) -> dict[str, Effective]:
        if (
            not isfinite(scene.time)
            or scene.time < 0
            or (self._last is not None and scene.time < self._last)
        ):
            raise ValueError("expected a finite, nondecreasing simulation clock")
        if self._last == scene.time:
            return self.state.read(scene, self.config)
        self._last = scene.time
        completed = self._service.advance(scene.time)
        lost = self._links_at(scene)
        fresh, renew = self._detector.update(scene, lost)
        if fresh:
            scene = replace(
                scene, events=tuple(dict.fromkeys((*scene.events, *(i.event for i in fresh))))
            )
        for incident in fresh:
            self._route(scene, incident)
        for incident in renew:
            self._hedge(scene, incident)
        self._period(scene)
        while self._hedges and self._hedges[0][0] <= scene.time + 1e-10:
            self._install(scene, *heapq.heappop(self._hedges))
        for at, job in completed:
            self._reply(scene, at, job)
        self.state = self.state.active(scene, self.config)
        return self.state.aggregate(scene, self.config)

    def metrics(self) -> dict[str, float | int | None]:
        events = set()
        first: dict[int, float] = {}
        models: dict[int, float] = {}
        due: dict[int, float] = {}
        done: dict[int, bool] = {}
        generated = invalid = 0
        timings: list[float] = []
        for item in self.log:
            kind, eid = item["type"], item.get("event_id")
            if kind == "event":
                events.add(eid)
            elif kind == "dispatch" and eid is not None:
                due[item["job_id"]] = item["deadline"]
            elif kind == "reply":
                generated += item["attempts"]
                invalid += item["invalid_outputs"]
                if item["inference_ms"] is not None:
                    timings.append(item["inference_ms"])
                if eid is not None:
                    done[item["job_id"]] = item["missed"] or not item["accepted"]
            elif kind == "protection":
                latency = item["latency"] * 1000.0
                first[eid] = min(first.get(eid, latency), latency)
                if item["source"] != "hedge":
                    models[eid] = min(models.get(eid, latency), latency)
        now = self._last or 0.0
        outcomes = [done.get(j, True) for j, d in due.items() if j in done or now >= d]
        return {
            "calls": self._count,
            "events": len(events),
            "generated_replies": generated,
            "invalid_replies": invalid,
            "invalid_rate": invalid / generated if generated else 0.0,
            "measured_calls": len(timings),
            "mean_inference_ms": fmean(timings) if timings else None,
            "misses": sum(outcomes),
            "event_calls": len(due),
            "resolved_calls": len(outcomes),
            "dmr": sum(outcomes) / len(outcomes) if outcomes else 0.0,
            "mean_protection_ms": fmean(first.values()) if first else None,
            "mean_model_ms": fmean(models.values()) if models else None,
            "unprotected": len(events - first.keys()),
        }
