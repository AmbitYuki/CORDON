from __future__ import annotations

from dataclasses import asdict
import numpy as np

from ..calibration import Calibrator
from ..cognition import RuntimeConfig, deadline, dispatch, hedge_values
from ..config import Config
from ..core import Entity, Event, LATTICE, Proposal, Token
from ..geometry import GeometryConfig, cap_matrix, compile_matrix, floor_matrix
from ..geometry.ellipsoids import multipliers
from ..language import quantile
from ..simulation import World


def worked_example():
    """Illustrative slot masses matching the mode and quantile given in Appendix E."""
    law = {1.5: 0.05, 1.6: 0.17, 1.7: 0.40, 1.8: 0.24, 1.9: 0.09, 2.0: 0.05}
    token = Token("D2", 3, 1.7, "long", "heading", 1.0, "hard")
    proposal = Proposal(token, tuple(law.get(x, 0.0) for x in LATTICE))
    obj = Entity(
        "D2",
        "intruder",
        np.array([9.6, 5.8, 1.5]),
        np.array([-1.4, -0.5, 0.0]),
        np.diag([0.27, 0.20, 0.17]) ** 2,
        0.05**2 * np.eye(3),
    )
    cfg = GeometryConfig()
    cal = Calibrator({"intruder": 1.19})(proposal, "intruder")
    floor = floor_matrix(obj, cfg)
    q = compile_matrix(obj, floor, cal, cfg)
    cap = cap_matrix(floor, cfg.cap)
    event = Event("intruder", "U0", "D2", 1.2)
    scheduling = RuntimeConfig(jitter=False)
    budget = deadline(event, scheduling)
    mag, speed = hedge_values(event.ttc, scheduling)
    selected = dispatch(obj.kind, budget, True, 0.0, scheduling)
    fallback = dispatch(obj.kind, budget, False, 0.0, scheduling)
    return {
        "source": "Appendix E; illustrative slot law and extent",
        "mode": token.mag,
        "law": proposal.probs,
        "lattice": LATTICE,
        "quantile": quantile(proposal.probs, 0.1),
        "factor": 1.19,
        "calibrated": cal.mag,
        "axis_multipliers": multipliers(cal, cfg.cap),
        "floor": floor,
        "compiled": q,
        "cap": cap,
        "min_eig_compiled_minus_floor": np.linalg.eigvalsh(q - floor)[0],
        "min_eig_cap_minus_compiled": np.linalg.eigvalsh(cap - q)[0],
        "deadline_seconds": budget,
        "hedge_mag": mag,
        "hedge_speed_fraction": speed / scheduling.vmax,
        "link_up": selected.endpoint if selected else None,
        "link_down": fallback.endpoint if fallback else None,
    }


def inspect_scene(config: Config, scenario: str, seed: int):
    scene = World(scenario, seed, config.simulation).observe()
    backend = config.model.build()
    reply = backend.propose(scene, None, "deliberative")
    cal = config.model.calibrator()
    audit = []
    for proposal in reply.proposals:
        entity = scene.entities[proposal.token.id]
        token = cal(proposal, entity.kind)
        q0 = floor_matrix(entity, config.geometry)
        q1 = compile_matrix(entity, q0, token, config.geometry)
        upper = cap_matrix(q0, config.geometry.cap_for(entity.kind))
        audit.append(
            {
                "raw": asdict(proposal.token),
                "calibrated": token.mag,
                "quantile": quantile(proposal.probs, config.model.epsilon),
                "entity_class": entity.kind,
                "floor": q0,
                "q": q1,
                "cap": upper,
                "gate_order_only": entity.kind == "gate",
                "min_eig_gap": [np.linalg.eigvalsh(q1 - q0)[0], np.linalg.eigvalsh(upper - q1)[0]],
            }
        )
    return {
        "scenario": scenario,
        "seed": seed,
        "request": backend.last_audit.as_dict(),
        "audit": audit,
        "precedence": reply.precedence,
    }
