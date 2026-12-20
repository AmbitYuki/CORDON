from __future__ import annotations

from collections.abc import Mapping

from ..core import Event, LATTICE, Reply, Scene
from .grammar import masked_softmax
from .request import InferenceAudit, gate_edges, prepare_request, validate_output
from .scene import compact_json

PROFILES = {
    "building": (1, 1.05, 0.060, 0.05, "iso", "body", 4),
    "ground": (2, 1.16, 0.085, 0.14, "long", "heading", 2),
    "intruder": (3, 1.32, 0.135, 0.30, "long", "heading", 1),
    "gate": (1, 1.00, 0.045, 0.00, "iso", "body", 2),
    "gust": (2, 1.12, 0.085, 0.13, "wide", "body", 1),
    "uav": (1, 1.02, 0.050, 0.07, "iso", "body", 1),
}
REACTIONS = {
    "gate": "YIELD",
    "ground": "CLIMB",
    "uav": "SPREAD",
    "building": "SIDESTEP",
    "intruder": "SIDESTEP",
    "gust": "SIDESTEP",
}
SPREAD = {"deliberative": 1.0, "remote": 1.08, "onboard": 1.18}


def _record(item: dict, endpoint: str) -> tuple[dict, tuple[float, ...]]:
    kind = item["cls"]
    tier, base, sigma, gain, shape, frame, ttl = PROFILES[kind]
    ttc = item["ttc"]
    urgency = 0.0 if ttc is None else max(0.0, 1.0 - ttc / 3.0)
    center = base + gain * urgency
    width = sigma * SPREAD[endpoint] * (1.0 + 0.18 * urgency)
    law = masked_softmax([-0.5 * ((x - center) / width) ** 2 for x in LATTICE])
    mode = LATTICE[max(range(len(law)), key=law.__getitem__)]
    return {
        "id": item["id"],
        "tier": min(3, tier + int(urgency > 0.65)),
        "mag": mode,
        "shape": shape,
        "frame": frame,
        "ttl": ttl,
        "mode": "soft",
    }, law


class SurrogateBackend:
    """Deterministic context-dependent slot laws for CPU-only simulation."""

    def __init__(self, top_m: int = 8, *, grammar: bool = True, salience: bool = True):
        if top_m < 1:
            raise ValueError("top_m must be positive")
        self.top_m = top_m
        self.grammar = grammar
        self.salience = salience
        self.last_audit: InferenceAudit | None = None

    def propose(
        self,
        scene: Scene,
        event: Event | None,
        endpoint: str,
        *,
        annotations: Mapping[str, str] | None = None,
    ) -> Reply:
        self.last_audit = None
        req = prepare_request(
            scene, event, endpoint, self.top_m, annotations, salience=self.salience
        )
        rows, laws = [], {}
        for obj in req.records:
            if obj["id"] in req.ids:
                row, laws[obj["id"]] = _record(obj, endpoint)
                rows.append(row)
        if req.local and rows:
            data = {"action": REACTIONS[req.records[0]["cls"]], **rows[0]}
        else:
            data = {"buffers": rows, "precedence": gate_edges(req) if not req.local else []}
        reply, self.last_audit = validate_output(
            req,
            scene,
            compact_json(data),
            laws if self.grammar else None,
            "surrogate",
            decoding="constrained" if self.grammar else "point",
        )
        return reply
