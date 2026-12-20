from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from . import __version__
from .config import FAULTS, SCENARIOS, VARIANTS, load_config
from .experiments.audit import inspect_scene, worked_example
from .experiments.calibrate import calibration_run
from .experiments.episode import Episode, simulate
from .experiments.replay import verify
from .experiments.study import Study, run_study
from .storage import dump_json, write_json


def _positive(text: str):
    n = int(text)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser():
    app = argparse.ArgumentParser(
        prog="cordon", description="Semantic-buffer swarm simulation and experiment tools"
    )
    app.add_argument("--version", action="version", version=__version__)
    sub = app.add_subparsers(dest="command", required=True)
    run = sub.add_parser("episode", help="simulate one mission and save its complete replay")
    run.add_argument("--variant", choices=VARIANTS, default="cordon")
    run.add_argument("--fault", choices=FAULTS)
    run.add_argument("--seconds", type=float)
    run.add_argument("--n", type=_positive)
    run.add_argument("--no-report", action="store_true")
    run.add_argument("--no-verify", action="store_true")
    batch = sub.add_parser("study", help="run or resume a paired experimental design")
    batch.add_argument("design", type=Path)
    batch.add_argument("--workers", type=_positive, default=1)
    batch.add_argument("--dry-run", action="store_true")
    cal = sub.add_parser(
        "calibrate", help="fit per-class coefficients and measure held-out coverage"
    )
    cal.add_argument("--count", type=_positive, default=200)
    cal.add_argument("--rollouts", type=_positive, default=10)
    cal.add_argument("--seed", type=int, default=30001)
    cal.add_argument("--test-seed", type=int, default=30002)
    cal.add_argument("--alpha", type=float, default=0.10)
    cal.add_argument("--exhaustive", action="store_true")
    audit = sub.add_parser("audit", help="reconstruct the numerical examples in Appendix E")
    audit.add_argument("--out", type=Path)
    inspect = sub.add_parser(
        "inspect", help="save the serialized scene, raw slot laws and matrices"
    )
    for command in (run, inspect):
        command.add_argument("--scenario", choices=SCENARIOS, default="S6")
        command.add_argument("--seed", type=int, default=7)
    for command in (run, batch, inspect, cal):
        command.add_argument("--config", type=Path)
        command.add_argument("--out", type=Path, required=True)
    for command in (run, batch):
        command.add_argument("--checkpoint-dir", type=Path)
        command.add_argument("--device")
    for command in (run, batch, inspect):
        command.add_argument("--factors", type=Path)
    for name, help_text in [
        ("verify", "re-integrate controls and compare saved positions"),
        ("report", "regenerate offline playback, events and figure"),
    ]:
        reader = sub.add_parser(name, help=help_text)
        reader.add_argument("folder", type=Path)
    return app


def _print(obj):
    print(dump_json(obj, pretty=True))


def run_command(args):
    cmd = args.command
    if cmd == "audit":
        result = worked_example()
        if args.out:
            write_json(args.out, result)
        _print(result)
        return
    if cmd in {"verify", "report"}:
        episode = Episode.load(args.folder)
        if cmd == "verify":
            status = verify(episode)
            write_json(args.folder / "verification.json", status)
            _print(status)
        else:
            from .reporting.playback import export_reports

            export_reports(episode, args.folder)
            _print({"report": args.folder / "replay.html"})
        return
    config = load_config(args.config)
    if cmd in {"episode", "study"}:
        config = replace(
            config,
            learning=replace(
                config.learning,
                checkpoint_dir=str(args.checkpoint_dir or config.learning.checkpoint_dir),
                device=args.device or config.learning.device,
            ),
        )
    if getattr(args, "factors", None):
        config = replace(config, model=replace(config.model, factors=str(args.factors)))
    if cmd == "inspect":
        result = inspect_scene(config, args.scenario, args.seed)
        write_json(args.out, result)
        _print({"audit": args.out, "records": len(result["audit"])})
    elif cmd == "calibrate":
        from .reporting.plots import coverage_figure

        result = calibration_run(
            config,
            args.out,
            args.count,
            args.rollouts,
            args.seed,
            args.test_seed,
            args.alpha,
            args.exhaustive,
        )
        coverage_figure(args.out)
        _print(result)
    elif cmd == "episode":
        config = config.derive(variant=args.variant, seconds=args.seconds, fault=args.fault)
        episode = simulate(config, args.scenario, args.seed, args.n)
        episode.save(args.out)
        if not args.no_verify:
            write_json(args.out / "verification.json", verify(Episode.load(args.out)))
        if not args.no_report:
            from .reporting.playback import export_reports

            export_reports(episode, args.out)
        _print(episode.summary)
    elif cmd == "study":
        study = Study.load(args.design)
        if args.dry_run:
            _print(
                {
                    "trials": sum(1 for _ in study.trials()),
                    "design": study,
                    "backend": config.model.backend,
                    "workers": args.workers,
                }
            )
            return
        rows = run_study(config, study, args.out, args.workers)
        _print(
            {
                "cells": len(rows),
                "episodes": sum(r["episodes"] for r in rows),
                "summary": args.out / "summary.csv",
            }
        )


def main(argv: list[str] | None = None):
    args = parser().parse_args(argv)
    try:
        run_command(args)
    except (OSError, ValueError, RuntimeError) as err:
        print(f"cordon: {err}", file=sys.stderr)
        return 2
    return 0
