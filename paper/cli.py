from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..storage import dump_json
from .design import MODELS, PROFILES, STAGES, base_config, select
from .pipeline import execute
from .publish import publish


def parser():
    app = argparse.ArgumentParser(
        prog="cordon-paper",
        description="Build the CORDON experiment matrix, resume trials, and publish figures and tables",
    )
    mode = app.add_mutually_exclusive_group()
    mode.add_argument(
        "--qwen-demo",
        action="store_true",
        help="Probe the real CPU model, simulate a short flight and verify the replay",
    )
    mode.add_argument("--reported", action="store_true", help="Redraw the supplied paper data only")
    mode.add_argument(
        "--render-only",
        action="store_true",
        help="Regenerate outputs from an existing study folder",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved plan without importing torch or fetching weights",
    )
    app.add_argument("--profile", choices=PROFILES, default="smoke")
    app.add_argument("--stages", nargs="+", choices=("all", *STAGES), default=["all"])
    app.add_argument(
        "--backbones",
        nargs="+",
        choices=MODELS,
        help="Real model profiles to evaluate for Table 13",
    )
    app.add_argument("--out", type=Path)
    app.add_argument("--config", type=Path, help="Override default simulator and model TOML")
    app.add_argument(
        "--workers", type=int, default=1, help="Episode processes for surrogate studies"
    )
    app.add_argument("--device", default="cpu", help="Learned policy device, e.g. cpu or cuda:0")
    app.add_argument(
        "--download",
        action="store_true",
        help="Explicitly fetch the selected model snapshots before evaluation",
    )
    return app


def run(args):
    if args.qwen_demo:
        if args.backbones or args.stages != ["all"] or args.workers != 1:
            raise ValueError("The demo uses a single process and a fixed set of probes")
        from .demo import run_demo

        return run_demo(args.out or Path("runs/qwen-demo"), args.config, args.download)
    root = args.out or Path("runs") / ("reported" if args.reported else args.profile)
    if args.reported or args.render_only:
        if args.download or args.backbones or args.config or args.stages != ["all"]:
            raise ValueError("Rendering cannot change experiment settings or download models")
        return publish(root, reported=args.reported)
    profile = PROFILES[args.profile]
    config = base_config(profile, args.config, root, args.device)
    plan = select(profile, args.stages, args.backbones, config)
    if args.dry_run:
        return plan
    execute(profile, config, plan, root, args.workers, args.download)
    if plan["stages"] == ("train",):
        return {"checkpoints": config.learning.checkpoint_dir, "steps": plan["training_steps"]}
    return {**publish(root), "planned_episodes": plan["total_episodes"]}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(dump_json(run(args), pretty=True))
    except (ImportError, ValueError, RuntimeError, OSError) as exc:
        print(f"cordon-paper: {exc}", file=sys.stderr)
        return 2
    return 0
