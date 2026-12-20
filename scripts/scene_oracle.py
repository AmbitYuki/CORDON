from __future__ import annotations

import argparse
from pathlib import Path

from cordon.calibration import SceneOracle, save_records
from cordon.config import SCENARIOS, load_config
from cordon.simulation import World
from cordon.storage import dump_json, write_json


def main():
    parser = argparse.ArgumentParser(
        description="Audit a selected proposal through the full 3D planner"
    )
    parser.add_argument("--scenario", choices=SCENARIOS, default="S3")
    parser.add_argument("--entity", default="D1")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--world-seed", type=int, default=7)
    parser.add_argument("--noise-seed", type=int, default=90001)
    parser.add_argument("--rollouts", type=int, default=10)
    parser.add_argument("--n", type=int)
    parser.add_argument("--filter", action="store_true")
    parser.add_argument("--ladder", action="store_true")
    parser.add_argument("--exhaustive", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    world = World(args.scenario, args.world_seed, cfg.simulation, args.n)
    backend = cfg.model.build()
    raw = backend.propose(world.observe(), None, "deliberative")
    proposal = next((r for r in raw.proposals if r.token.id == args.entity), None)
    if proposal is None:
        parser.error(
            "No proposal for that ID. Available: " + ", ".join(p.token.id for p in raw.proposals)
        )
    oracle = SceneOracle(
        world.truth(),
        proposal,
        duration=args.seconds,
        simulation=cfg.simulation,
        control=cfg.control,
        geometry=cfg.geometry,
        precedence=raw.precedence,
        use_filter=args.filter,
        check_reachability=args.ladder,
    )
    record = oracle.record(args.noise_seed, rollouts=args.rollouts, exhaustive=args.exhaustive)
    save_records(args.out / "record.json", [record])
    report = {
        "source": "scene3d",
        "args": vars(args),
        "backend": cfg.model.backend,
        "world": world.truth(),
        "mode_example": oracle.run(proposal.token.mag, args.noise_seed),
        "oracle": record.oracle,
        "monotone": record.monotone,
        "candidates": len(record.trials),
    }
    write_json(args.out / "report.json", report)
    print(dump_json({"oracle": record.oracle, "trials": record.trials}, pretty=True))


if __name__ == "__main__":
    main()
