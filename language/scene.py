from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from types import MappingProxyType

import numpy as np

from ..core import Entity, Event, Scene

CLASS_WEIGHTS = MappingProxyType(
    {
        "building": 1.0,
        "ground": 1.3,
        "intruder": 2.0,
        "gate": 1.2,
        "gust": 1.5,
        "uav": 0.85,
    }
)


@dataclass(frozen=True, slots=True)
class Salience:
    id: str
    ttc: float
    score: float


def time_to_contact(ego: Entity, other: Entity, *, dt: float = 0.01, eps: float = 1e-6) -> float:
    """Equation 7, using symmetric differences of a local relative-motion prediction."""
    if dt <= 0.0 or eps <= 0.0:
        raise ValueError("dt and eps must be positive")
    r = ego.pos - other.pos
    v = ego.vel - other.vel
    matrix = other.extent
    if matrix[0, 1] == 0.0 and matrix[0, 2] == 0.0 and matrix[1, 2] == 0.0:
        inv = 1.0 / matrix.diagonal()
        wr, wv = inv * r, inv * v
    else:
        wr, wv = np.linalg.solve(matrix, np.stack((r, v), axis=1)).T
    radius2 = float(r @ wr)
    if radius2 <= 1.0:
        return 0.0
    base = radius2 + dt**2 * float(v @ wv)
    cross = 2.0 * dt * float(v @ wr)
    s_plus = math.sqrt(max(0.0, base + cross))
    s_minus = math.sqrt(max(0.0, base - cross))
    closing = (s_minus - s_plus) / (2.0 * dt)
    return (math.sqrt(radius2) - 1.0) / max(eps, closing)


def _fleet(scene: Scene) -> tuple[Entity, ...]:
    controlled = tuple(scene.entities[k] for k in sorted(scene.goals) if k in scene.entities)
    return controlled or tuple(e for e in scene.entities.values() if e.kind == "uav")


def rank_scene(
    scene: Scene,
    top_m: int = 8,
    event: Event | None = None,
    *,
    weights: Mapping[str, float] = CLASS_WEIGHTS,
    tau0: float = 0.5,
    salience: bool = True,
) -> tuple[Salience, ...]:
    """Rank by the shortest contact time across distinct controlled observers."""
    if top_m <= 0 or tau0 <= 0:
        raise ValueError("top_m and tau0 must be positive")
    fleet = _fleet(scene)
    if event is not None and event.subject in scene.entities:
        fleet = (scene.entities[event.subject],)
    ranked = []
    for obj in scene.entities.values():
        observers = tuple(e for e in fleet if e.id != obj.id)
        if fleet and not observers:
            continue
        ttc = min((time_to_contact(e, obj) for e in observers), default=math.inf)
        if event is not None and event.object == obj.id and math.isfinite(event.ttc):
            ttc = max(0.0, event.ttc)
        weight = weights.get(obj.kind, 1.0)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("invalid salience weight")
        ranked.append(Salience(obj.id, ttc, weight / (ttc + tau0)))
    if salience:
        ranked.sort(key=lambda item: (-item.score, item.id))
    if event is not None:
        ranked.sort(key=lambda item: item.id != event.object)
    if not salience and event is None:
        return tuple(ranked)
    return tuple(ranked[:top_m])


def _vector(values) -> list[float]:
    return [round(float(v), 1) or 0.0 for v in values]


def _time(value: float) -> float | None:
    return round(float(value), 2) if math.isfinite(value) else None


def _event(e: Event) -> dict:
    return {
        "type": e.kind,
        "subject": e.subject,
        "object": e.object,
        "ttc": _time(e.ttc),
        "severity": e.severity,
    }


def scene_payload(
    scene: Scene,
    ranking: tuple[Salience, ...],
    event: Event | None = None,
    annotations: Mapping[str, str] | None = None,
) -> dict:
    shown = {r.id for r in ranking}
    records = []
    for rank in ranking:
        e = scene.entities[rank.id]
        obj = {
            "id": e.id,
            "cls": e.kind,
            "pos": _vector(e.pos),
            "vel": _vector(e.vel),
            "ext": _vector(np.sqrt(np.diag(e.extent))),
            "ttc": _time(rank.ttc),
        }
        if e.kind == "gate":
            obj.update(aperture=round(float(e.aperture), 1), normal=_vector(e.normal))
        elif e.kind == "gust":
            obj["gust"] = _vector(e.gust)
        if annotations and e.id in annotations:
            name = annotations[e.id]
            if not isinstance(name, str) or len(name) > 256:
                raise ValueError("entity names must be strings of at most 256 characters")
            obj["name"] = name
        records.append(obj)
    payload = {"t": round(float(scene.time), 3)}
    if event is not None:
        payload.update(event=_event(event), local=records)
        if event.subject in scene.entities:
            subject = scene.entities[event.subject]
            shown.add(subject.id)
            payload["observer"] = {
                "id": subject.id,
                "pos": _vector(subject.pos),
                "vel": _vector(subject.vel),
            }
    else:
        payload.update(entities=records, events=[_event(e) for e in scene.events[-8:]])
    payload["fleet"] = sorted(scene.goals)
    payload["relations"] = [
        list(edge) for edge in sorted(scene.relations) if any(part in shown for part in edge)
    ]
    counts = Counter(e.kind for e in scene.entities.values() if e.id not in shown)
    payload["omitted"] = dict(sorted(counts.items()))
    return payload


def compact_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def serialize_scene(
    scene: Scene,
    top_m: int = 8,
    event: Event | None = None,
    *,
    annotations: Mapping[str, str] | None = None,
    salience: bool = True,
) -> str:
    ranked = rank_scene(scene, top_m, event, salience=salience or event is not None)
    return compact_json(scene_payload(scene, ranked, event, annotations))
