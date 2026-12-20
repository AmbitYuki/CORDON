from __future__ import annotations

import numpy as np

from ..simulation import World, WorldConfig
from .episode import Episode


def verify(episode: Episode, tolerance: float = 1e-8) -> dict:
    """Replay all commands against an independent world with the recorded seed."""
    meta = episode.metadata
    config = WorldConfig(**meta["config"]["simulation"])
    world = World(meta["scenario"], meta["seed"], config, len(meta["agents"]))
    expected = {round(row["t"] / config.dt): row for row in episode.frames}
    if (
        len(episode.actions) != episode.summary["steps"]
        or not {0, len(episode.actions)} <= expected.keys()
    ):
        raise ValueError("Incomplete episode")
    worst = 0.0

    def check(tick):
        scene = world.truth()
        nonlocal worst
        frame = expected[tick]
        for key, state in scene.entities.items():
            delta = np.linalg.norm(state.pos - np.asarray(frame["p"][key]))
            if not np.isfinite(delta) or delta > tolerance:
                raise ValueError(f"Position mismatch at tick {tick} for {key}")
            worst = max(worst, float(delta))
        if frame["passed"] != {k: sorted(v) for k, v in world.passed.items()}:
            raise ValueError(f"Gate state mismatch at tick {tick}")

    check(0)
    for tick, action in enumerate(episode.actions):
        if tick != action["tick"]:
            raise ValueError("Invalid control tick sequence")
        world.step({k: np.asarray(v, dtype=float) for k, v in action["u"].items()})
        if tick + 1 in expected:
            check(tick + 1)
    if (bool(world.collision), bool(world.success)) != (
        episode.summary["collision"],
        episode.summary["success"],
    ):
        raise ValueError("Terminal outcome mismatch")
    for field, actual in (("dmin", world.min_clearance), ("path_length", world.path_length)):
        if not np.isclose(actual, episode.summary[field], rtol=0, atol=tolerance):
            raise ValueError(f"Replay differs in {field}")
    return {
        "verified": True,
        "ticks": len(episode.actions),
        "frames": len(expected),
        "max_position_error": worst,
    }
