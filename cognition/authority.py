from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from math import exp, isfinite

import numpy as np

from cordon.core import Edge, Effective, Event, Proposal, Reply, Scene, Token, Vec, Weighted

from cordon.geometry.snapshot import FrozenGeometry, FrozenWeighted

from .profiles import RuntimeConfig


@dataclass(frozen=True, slots=True)
class Anchor:
    id: str
    kind: str
    relations: frozenset[Edge]
    pos: Vec
    vel: Vec
    subject: str | None = None

    @classmethod
    def capture(cls, scene: Scene, key: str, subject: str | None) -> Anchor:
        obj = scene.entities[key]
        related = frozenset(
            e for e in scene.relations if e[2] == key and (not subject or e[0] == subject)
        )
        return cls(
            key, obj.kind, related, tuple(map(float, obj.pos)), tuple(map(float, obj.vel)), subject
        )

    def matches(self, scene: Scene, relations: set[Edge]) -> bool:
        obj = scene.entities.get(self.id)
        if obj is None or obj.kind != self.kind or not self.relations <= relations:
            return False
        if obj.kind not in ("gate", "gust"):
            return True
        return not any(
            r[2] == self.id
            and (not self.subject or r[0] == self.subject)
            and r not in self.relations
            for r in relations
        )

    def drift(self, scene: Scene, elapsed: float) -> float:
        obj = scene.entities[self.id]
        residual = obj.pos - np.asarray(self.pos) - elapsed * np.asarray(self.vel)
        try:
            return float(np.sqrt(max(0.0, residual @ np.linalg.solve(obj.cov, residual))))
        except np.linalg.LinAlgError:
            return float("inf")


@dataclass(frozen=True, slots=True)
class Directive:
    id: str
    issued: float
    ttl: float
    source: str
    recipients: tuple[str, ...]
    tokens: tuple[Token, ...] = ()
    speed_cap: float | None = None
    alt_floor: float | None = None
    precedence: tuple[Edge, ...] = ()
    route: tuple[Vec, ...] = ()
    anchors: tuple[Anchor, ...] = ()
    observed: float = 0.0
    snapshot: FrozenGeometry | None = None

    @property
    def key(self) -> tuple[int, float, str]:
        priority = {"mission": 0, "hedge": 0, "deliberative": 1, "remote": 2, "onboard": 2}
        return priority[self.source], self.issued, self.id

    def authority(self, now: float, decay: float, smooth: bool = True) -> float:
        if now < self.issued - 1e-10:
            return 0.0
        if not smooth:
            return float(now <= self.issued + self.ttl + 1e-10)
        return exp(-max(0.0, now - self.issued - self.ttl) / decay)

    def valid(self, scene: Scene, relations: set[Edge]) -> bool:
        return all(a.matches(scene, relations) for a in self.anchors)

    def route_valid(self, scene: Scene, limit: float) -> bool:
        return all(a.drift(scene, scene.time - self.observed) <= limit for a in self.anchors)


def acyclic_order(edges: dict[Edge, tuple[int, float, str]]) -> tuple[Edge, ...]:
    """Insert strongest precedence edges first. A path back to the tail closes a cycle."""
    graphs: dict[str, dict[str, set[str]]] = {}
    accepted = []
    for edge in sorted(edges, key=lambda key: (edges[key], key), reverse=True):
        tail, head, gate = edge
        graph = graphs.setdefault(gate, {})
        pending = [head]
        seen = set()
        while pending:
            key = pending.pop()
            if key == tail:
                break
            if key not in seen:
                seen.add(key)
                pending.extend(graph.get(key, ()))
        else:
            graph.setdefault(tail, set()).add(head)
            accepted.append(edge)
    return tuple(sorted(accepted))


@dataclass(slots=True)
class _Accumulator:
    speed: float
    altitude: float
    edges: dict[Edge, tuple[int, float, str]] = field(default_factory=dict)
    buffers: dict[tuple[Token, FrozenGeometry | None], float] = field(default_factory=dict)
    route: tuple[Vec, ...] = ()
    key: tuple[int, float, str] = (-1, 0.0, "")

    def output(self) -> Effective:
        def order(key: tuple[Token, FrozenGeometry | None]) -> tuple:
            t, snap = key
            return t.id, t.tier, t.mag, t.shape, t.frame, t.ttl, t.mode, snap is not None, snap

        buffers = []
        for key in sorted(self.buffers, key=order):
            token, snapshot = key
            weight = self.buffers[key]
            buffers.append(
                Weighted(token, weight)
                if snapshot is None
                else FrozenWeighted(token, weight, snapshot=snapshot)
            )
        return Effective(
            tuple(buffers),
            self.speed,
            self.altitude,
            acyclic_order(self.edges),
            self.route,
        )


@dataclass(frozen=True, slots=True)
class DirectiveSet:
    items: frozenset[Directive] = frozenset()

    def join(self, other: DirectiveSet) -> DirectiveSet:
        return DirectiveSet(self.items | other.items)

    def extend(self, items: Iterable[Directive]) -> DirectiveSet:
        return DirectiveSet(self.items.union(items))

    def active(self, scene: Scene, cfg: RuntimeConfig) -> DirectiveSet:
        relations = set(scene.relations)
        return DirectiveSet(
            frozenset(
                d
                for d in self.items
                if d.authority(scene.time, cfg.decay, cfg.authority_decay) >= cfg.decay_cutoff
                and (
                    d.tokens
                    or d.speed_cap is not None
                    or d.alt_floor is not None
                    or scene.time <= d.issued + d.ttl + 1e-10
                )
                and d.valid(scene, relations)
            )
        )

    def read(self, scene: Scene, cfg: RuntimeConfig) -> dict[str, Effective]:
        return self.active(scene, cfg).aggregate(scene, cfg)

    def aggregate(self, scene: Scene, cfg: RuntimeConfig) -> dict[str, Effective]:
        """Fold an active snapshot already checked against the current scene."""
        views = {uid: _Accumulator(cfg.vmax, cfg.zlo) for uid in scene.goals}
        latest: dict[str, tuple[float, str]] = {}
        if cfg.merge_mode == "lww":
            for d in self.items:
                for uid in d.recipients:
                    latest[uid] = max(latest.get(uid, (-1.0, "")), (d.issued, d.id))
        for d in self.items:
            weight = d.authority(scene.time, cfg.decay, cfg.authority_decay)
            if weight <= 0:
                continue
            unexpired = scene.time <= d.issued + d.ttl + 1e-10
            use_route = unexpired and d.route and d.route_valid(scene, cfg.drift_bound)
            for uid in d.recipients:
                view = views.get(uid)
                if view is None or (latest and (d.issued, d.id) != latest.get(uid)):
                    continue
                if d.speed_cap is not None:
                    cap = min(cfg.vmax, max(0.0, d.speed_cap))
                    view.speed = min(view.speed, cfg.vmax + weight * (cap - cfg.vmax))
                if d.alt_floor is not None:
                    floor = min(cfg.zhi, max(cfg.zlo, d.alt_floor))
                    view.altitude = max(view.altitude, cfg.zlo + weight * (floor - cfg.zlo))
                for tok in d.tokens:
                    if tok.id != uid and tok.id in scene.entities:
                        key = tok, d.snapshot
                        view.buffers[key] = max(view.buffers.get(key, 0.0), weight)
                if not unexpired:
                    continue
                for edge in d.precedence:
                    j, i, g = edge
                    if (
                        j in views
                        and i in views
                        and g in scene.entities
                        and scene.entities[g].kind == "gate"
                    ):
                        view.edges[edge] = max(view.edges.get(edge, d.key), d.key)
                if use_route and (d.key, d.route) > (view.key, view.route):
                    view.key, view.route = d.key, d.route
        return {uid: v.output() for uid, v in views.items()}


def _order(uid: str) -> tuple[int, str]:
    return (int(uid[1:]) if uid[1:].isdigit() else 10**9, uid)


def _act(reply: Reply, scene: Scene, event: Event, cfg: RuntimeConfig) -> Reply:
    uid, oid = event.subject, event.object
    subject, obj = scene.entities[uid], scene.entities[oid]
    match reply.action:
        case "HOLD":
            return replace(reply, speed_cap=min(reply.speed_cap or cfg.vmax, cfg.speed_floor))
        case "YIELD" if obj.kind == "gate":
            earlier = [
                v
                for v in scene.goals
                if _order(v) < _order(uid) and (v, "passes-through", oid) in scene.relations
            ]
            if earlier:
                return replace(
                    reply, precedence=reply.precedence + ((uid, max(earlier, key=_order), oid),)
                )
        case "CLIMB":
            return replace(
                reply,
                alt_floor=max(
                    reply.alt_floor or cfg.zlo, min(float(subject.pos[2]) + 0.45, cfg.zhi)
                ),
            )
        case "SIDESTEP" | "SPREAD":
            if not any(p.token.id == oid for p in reply.proposals) and oid != uid:
                mag = 1.2 if reply.action == "SPREAD" else 1.3
                law = tuple(1.0 if abs(v / 10 - mag) < 1e-8 else 0.0 for v in range(10, 31))
                shape = "iso" if reply.action == "SPREAD" else "wide"
                p = Proposal(Token(oid, 2, mag, shape, "heading", 1.0, "soft"), law)
                return replace(reply, proposals=(*reply.proposals, p))
    return reply


def issue(
    reply: Reply,
    snapshot: Scene,
    event: Event | None,
    endpoint: str,
    recipients: tuple[str, ...],
    job_id: int,
    now: float,
    cfg: RuntimeConfig,
    transform: Callable[[Proposal, str], Token],
) -> list[Directive]:
    """Turn one typed reply into independently guarded records sharing one LWW key."""
    if event:
        reply = _act(reply, snapshot, event, cfg)
    subject = event.subject if event else None
    name = f"model-{job_id:09d}"
    result = []
    ttl = max((p.token.ttl for p in reply.proposals), default=1.0)
    scope = {event.object} if event else set()
    for p in reply.proposals:
        obj = snapshot.entities.get(p.token.id)
        if obj is None or obj.kind == "gate":
            continue
        t = transform(p, obj.kind)
        anchor = Anchor.capture(snapshot, obj.id, subject)
        result.append(
            Directive(
                name,
                now,
                t.ttl,
                endpoint,
                recipients,
                tokens=(t,),
                anchors=(anchor,),
                observed=snapshot.time,
                snapshot=None if cfg.reanchor else FrozenGeometry.capture(obj),
            )
        )
        if reply.route:
            scope.add(obj.id)
    for edge in reply.precedence:
        j, i, g = edge
        if (
            i == j
            or i not in snapshot.goals
            or j not in snapshot.goals
            or g not in snapshot.entities
        ):
            continue
        if snapshot.entities[g].kind != "gate":
            continue
        anchor = Anchor.capture(snapshot, g, j)
        result.append(
            Directive(
                name,
                now,
                ttl,
                endpoint,
                recipients,
                precedence=(edge,),
                anchors=(anchor,),
                observed=snapshot.time,
            )
        )
    speed = reply.speed_cap
    altitude = reply.alt_floor
    if speed is not None and (not isfinite(speed) or speed <= 0):
        speed = None
    if altitude is not None and not isfinite(altitude):
        altitude = None
    if speed is not None or altitude is not None:
        anchors = (Anchor.capture(snapshot, event.object, subject),) if event else ()
        result.append(
            Directive(
                name,
                now,
                ttl,
                endpoint,
                recipients,
                speed_cap=speed,
                alt_floor=altitude,
                anchors=anchors,
                observed=snapshot.time,
            )
        )
    if reply.route and all(len(p) == 3 and all(map(isfinite, p)) for p in reply.route):
        if not scope:
            scope.update(snapshot.entities)
        anchors = tuple(Anchor.capture(snapshot, k, subject) for k in sorted(scope))
        result.append(
            Directive(
                name,
                now,
                ttl,
                endpoint,
                recipients,
                route=reply.route,
                anchors=anchors,
                observed=snapshot.time,
            )
        )
    return result
