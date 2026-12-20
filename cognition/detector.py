from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from cordon.core import Entity, Event, Scene, Token
from cordon.geometry.snapshot import FrozenGeometry
from cordon.language import time_to_contact

from .authority import Anchor, Directive
from .profiles import RuntimeConfig


@dataclass(slots=True)
class Incident:
    id: int
    event: Event
    raised: float
    last_seen: float
    next_renewal: float = 0.0
    generation: int = 0


def deadline(event: Event, cfg: RuntimeConfig) -> float:
    return event.ttc - cfg.application - cfg.guard


def hedge_values(ttc: float, cfg: RuntimeConfig) -> tuple[float, float]:
    margin = max(0.0, cfg.hedge_reference / max(1e-8, ttc) - 1.0)
    return (
        min(cfg.hedge_cap, 1.0 + cfg.hedge_gain * margin),
        max(cfg.speed_floor, cfg.vmax * min(1.0, ttc / cfg.hedge_reference)),
    )


def hedge_directive(incident: Incident, scene: Scene, cfg: RuntimeConfig) -> Directive:
    event = incident.event
    obj = scene.entities[event.object]
    mag, speed = hedge_values(event.ttc, cfg)
    tokens = (
        () if obj.kind == "gate" else (Token(obj.id, 3, mag, "iso", "body", cfg.hedge_ttl, "soft"),)
    )
    return Directive(
        f"hedge-{incident.id:09d}-{incident.generation:06d}",
        scene.time + cfg.hedge_delay,
        cfg.hedge_ttl,
        "hedge",
        (event.subject,),
        tokens,
        speed,
        anchors=(Anchor.capture(scene, obj.id, event.subject),),
        observed=scene.time,
        snapshot=FrozenGeometry.capture(obj) if tokens and not cfg.reanchor else None,
    )


def _pair(
    ego: Entity, obj: Entity, rel: set[tuple[str, str, str]], cfg: RuntimeConfig
) -> Event | None:
    r = obj.pos - ego.pos
    if obj.kind == "gate":
        if (ego.id, "passes-through", obj.id) not in rel:
            return None
        distance = float(r @ obj.normal)
        if not 0 < distance < cfg.gate_range or r @ r - distance**2 > 2.25:
            return None
        closing = float(ego.vel @ obj.normal)
        if closing <= 0.15:
            return None
        return Event("gate_queue", ego.id, obj.id, min(cfg.trigger, distance / closing), "mid")
    if obj.kind == "gust" and (ego.id, "inside", obj.id) in rel:
        return Event("gust_entry", ego.id, obj.id, 0.0)
    w = ego.vel - obj.vel
    approach = float(r @ w)
    if approach <= 0.0:
        return None
    if obj.kind == "uav":
        speed2 = float(w @ w)
        if speed2 < 0.25**2 or r @ r - approach**2 / speed2 > 1.15**2:
            return None
    ttc = time_to_contact(ego, obj)
    if ttc >= cfg.trigger:
        return None
    kind = {
        "intruder": "intruder",
        "ground": "cut_in",
        "gust": "gust_approach",
        "uav": "peer",
        "building": "closing",
    }.get(obj.kind, "closing")
    return Event(kind, ego.id, obj.id, float(ttc), "high" if ttc < 1.5 else "mid")


class Detector:
    def __init__(self, cfg: RuntimeConfig):
        self.cfg = cfg
        self._live: dict[tuple[str, str, str], Incident] = {}
        self._counter = 0

    def update(self, scene: Scene, lost: set[str]) -> tuple[list[Incident], list[Incident]]:
        cfg = self.cfg
        relations = set(scene.relations)
        candidates = []
        for uid in sorted(scene.goals):
            ego = scene.entities[uid]
            nearby = []
            for k, obj in scene.entities.items():
                if uid == k:
                    continue
                event = _pair(ego, obj, relations, cfg)
                if event:
                    nearby.append(event)
            candidates.extend(nearby)
            if uid in lost:
                others = [key for key in scene.entities if key != uid]
                if others:
                    target = min(nearby, key=lambda e: e.ttc, default=None)
                    key = (
                        target.object
                        if target
                        else min(
                            others,
                            key=lambda k: float(
                                (scene.entities[k].pos - ego.pos)
                                @ (scene.entities[k].pos - ego.pos)
                            ),
                        )
                    )
                    candidates.append(
                        Event("link_loss", uid, key, min(1.68, target.ttc) if target else 1.68)
                    )
        for event in scene.events:
            if (
                event.subject in scene.goals
                and event.object in scene.entities
                and event.subject != event.object
                and isfinite(event.ttc)
                and (event.severity == "high" or event.ttc < cfg.trigger)
            ):
                candidates.append(event)
        fresh, renew = [], []
        seen: set[tuple[str, str, str]] = set()
        for event in sorted(candidates, key=lambda e: (e.ttc, e.subject, e.object, e.kind)):
            key = (event.subject, event.object, event.kind)
            if key in seen:
                continue
            seen.add(key)
            incident = self._live.get(key)
            if incident is None:
                self._counter += 1
                incident = Incident(self._counter, event, scene.time, scene.time)
                self._live[key] = incident
                fresh.append(incident)
            else:
                incident.last_seen, incident.event = scene.time, event
                if (
                    event.ttc < cfg.trigger
                    and scene.time >= incident.next_renewal
                    and event.kind not in ("gate_queue", "gust_entry", "link_loss")
                ):
                    renew.append(incident)
        for key in list(self._live):
            if key not in seen and scene.time - self._live[key].last_seen >= cfg.release_grace:
                del self._live[key]
        return fresh, renew
