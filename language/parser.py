from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import json
import math

from ..core import LATTICE, Proposal, Reply, Scene, Token
from .grammar import ACTIONS, SLOTS, normalize


def _unique(pairs: list[tuple[str, object]]) -> dict:
    fields = dict(pairs)
    if len(pairs) != len(fields):
        raise ValueError("duplicate JSON field")
    return fields


def _number(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a JSON number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def _token(record: dict) -> Token:
    if set(record) != {"id", *SLOTS}:
        raise ValueError("expected exactly id, tier, mag, shape, frame, ttl, mode")
    if type(record["tier"]) is not int:
        raise ValueError("tier must be an integer")
    for name in ("mag", "ttl"):
        _number(record[name], name)
    for name, values in SLOTS.items():
        if record[name] not in values:
            raise ValueError(f"invalid {name}")
    return Token(
        record["id"],
        record["tier"],
        float(record["mag"]),
        record["shape"],
        record["frame"],
        float(record["ttl"]),
        record["mode"],
    )


def _read_extras(obj: dict, scene: Scene) -> dict:
    speed = obj.get("speed_cap")
    alt = obj.get("alt_floor")
    if speed is not None:
        speed = _number(speed, "speed_cap")
        if speed <= 0.0:
            raise ValueError("speed cap must be positive")
    if alt is not None:
        alt = _number(alt, "alt_floor")
    edges = obj.get("precedence", [])
    route = obj.get("route_hint", [])
    if not isinstance(edges, list) or not isinstance(route, list) or len(route) > 8:
        raise ValueError("invalid precedence or route_hint")
    accepted = set()
    for edge in edges:
        if (
            not isinstance(edge, list)
            or len(edge) != 3
            or any(not isinstance(s, str) for s in edge)
        ):
            raise ValueError("expected precedence [waiting,leading,gate]")
        if any(k not in scene.entities for k in edge):
            continue
        if (
            tuple(scene.entities[k].kind for k in edge) != ("uav", "uav", "gate")
            or edge[0] == edge[1]
        ):
            raise ValueError("invalid precedence endpoints")
        accepted.add(tuple(edge))
    points = []
    for point in route:
        if not isinstance(point, list) or len(point) != 3:
            raise ValueError("expected a 3D route point")
        points.append(tuple(_number(x, "route coordinate") for x in point))
    return dict(
        speed_cap=speed, alt_floor=alt, precedence=tuple(sorted(accepted)), route=tuple(points)
    )


def parse_reply(
    payload: str,
    scene: Scene,
    laws: Mapping[str, Sequence[float]] | None = None,
    *,
    reflex: bool | None = None,
    allowed_ids: Collection[str] | None = None,
) -> Reply:
    """Validate a buffer array, deliberative object or single event response."""
    data = json.loads(payload, object_pairs_hook=_unique, parse_constant=_constant)
    extras = {}
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict) and "action" in data:
        if data["action"] not in ACTIONS:
            raise ValueError("invalid reflex action")
        extras["action"] = data.pop("action")
        records = [data]
    elif isinstance(data, dict) and "buffers" in data:
        if set(data) - {"buffers", "speed_cap", "alt_floor", "precedence", "route_hint"}:
            raise ValueError("unknown deliberative field")
        records = data["buffers"]
        extras = _read_extras(data, scene)
    else:
        raise ValueError("invalid response envelope")
    if reflex is not None and reflex != ("action" in extras):
        raise ValueError("unexpected response grammar")
    if not isinstance(records, list):
        raise ValueError("expected a JSON buffer array")
    seen = set()
    proposals = []
    for obj in records:
        if not isinstance(obj, dict) or not isinstance(obj.get("id"), str):
            raise ValueError("buffer must name one entity")
        key = obj["id"]
        if key not in scene.entities or (allowed_ids is not None and key not in allowed_ids):
            continue
        if key in seen:
            raise ValueError("duplicate entity record")
        seen.add(key)
        token = _token(obj)
        if laws is None:
            probs = tuple(float(v == token.mag) for v in LATTICE)
        elif key in laws:
            probs = normalize(laws[key])
        else:
            raise ValueError(f"missing magnitude distribution for {key}")
        proposals.append(Proposal(token, probs))
    if "action" in extras and not proposals:
        return Reply()
    return Reply(tuple(proposals), **extras)
