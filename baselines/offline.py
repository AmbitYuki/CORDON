from __future__ import annotations

from math import dist

import numpy as np

from ..language.scene import compact_json
from .contracts import Request


def _urgency(entity: dict) -> float:
    t = entity["ttc"]
    return max(0.0, 1.0 - t / 3.0) if t is not None else 0.0


def _waypoints(vehicle: dict, entities: list[dict]) -> list[list[float]]:
    """Choose a lateral bypass for the first intersecting projected obstacle."""
    start = np.asarray(vehicle["pos"], dtype=float)
    target = np.asarray(vehicle["target"], dtype=float)
    axis = target[:2] - start[:2]
    length = np.linalg.norm(axis)
    if length < 1.0:
        return [target.tolist()]
    forward = axis / length
    normal = np.array([-forward[1], forward[0]])
    candidates = []
    for e in entities:
        if e["cls"] in ("uav", "gate"):
            continue
        p = np.asarray(e["pos"], dtype=float)
        v = np.asarray(e["vel"], dtype=float)
        eta = np.clip((p[:2] - start[:2]) @ forward / 1.4, 0.0, 3.0)
        delta = p + eta * v - start
        s, lateral = delta[:2] @ forward, delta[:2] @ normal
        radius = max(e["ext"][:2]) + 0.95
        if not 0.35 < s < length - 0.35 or abs(lateral) >= radius:
            continue
        z = start[2] + (target[2] - start[2]) * s / length
        if abs(start[2] + delta[2] - z) > e["ext"][2] + 0.55:
            continue
        offset = lateral - radius if lateral >= 0 else lateral + radius
        candidates.append((s, float(np.clip(offset, -4.8, 4.8)), radius))
    if not candidates:
        return [target.tolist()]
    s, offset, radius = min(candidates)
    result = []
    for d in (max(0.25, s - radius), min(length - 0.25, s + radius)):
        waypoint = start[:2] + d * forward + offset * normal
        result.append([*np.round(waypoint, 2).tolist(), float(target[2])])
    return [*result, target.tolist()]


def _supervise(payload: dict) -> dict:
    agents = payload["vehicles"]
    vmin, vmax = payload["limits"]["speed"]
    zmin, zmax = payload["limits"]["z"]
    parameters = {}
    for uid, vehicle in agents.items():
        pos = np.asarray(vehicle["pos"])
        nearest = min(
            (dist(pos, other["pos"]) for key, other in agents.items() if key != uid), default=100.0
        )
        congestion = max(0.0, 1.0 - nearest / 2.5)
        threats = []
        for entity in payload["entities"]:
            if entity["cls"] in ("gate", "uav"):
                continue
            delta = np.asarray(entity["pos"]) - pos
            vel = np.asarray(entity["vel"]) - vehicle["vel"]
            t = float(np.clip(-delta @ vel / max(1e-6, vel @ vel), 0, 3))
            gap = np.linalg.norm(delta + t * vel) - max(entity["ext"][:2])
            risk = max(0.0, 1.0 - max(0.0, gap) / 2.5) * (1.0 - t / 4.0)
            threats.append((float(risk), entity["cls"]))
        risk, kind = max(threats, default=(0.0, ""))
        altitude = zmin
        if kind == "ground" and risk > 0.4 and not vehicle["gate"]:
            altitude = min(zmax, max(zmin, pos[2] + 0.35))
        speed = max(vmin, vmax * (1 - 0.46 * risk - 0.18 * congestion))
        parameters[uid] = [float(speed), float(altitude), 1.0 + 0.6 * congestion]
    return {"parameters": parameters}


def _local(payload: dict) -> dict:
    (vehicle,) = payload["vehicles"].values()
    threats = [e for e in payload["entities"] if e["cls"] != "gate" and _urgency(e) > 0]
    if not threats:
        return {"action": "GO"}
    hazard = max(threats, key=_urgency)
    if hazard["cls"] == "uav":
        action = "SPREAD"
    elif hazard["cls"] == "ground" and not vehicle["gate"]:
        action = "CLIMB"
    else:
        action = "YIELD"
    return {"action": action}


def generate(req: Request) -> str:
    """Run a deterministic policy on the exact observation available to each model."""
    data = req.payload
    if req.variant == "llm_waypoints":
        return compact_json(
            {
                "routes": {
                    uid: _waypoints(vehicle, data["entities"])
                    for uid, vehicle in data["vehicles"].items()
                }
            }
        )
    if req.variant == "semfilter_llm":
        gains = {"building": 1.08, "ground": 1.24, "intruder": 1.38, "gust": 1.22, "uav": 1.10}
        return compact_json(
            {
                "margins": {
                    e["id"]: round(gains[e["cls"]] + 0.28 * _urgency(e), 2)
                    for e in data["entities"]
                    if e["cls"] != "gate"
                }
            }
        )
    if req.variant == "uavgent":
        return compact_json(_supervise(data))
    return compact_json(_local(data))
