"""Command line entry point for explicit downloads and offline model diagnostics."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from ..core import Entity, Event, Scene
from .transformers_backend import TransformersBackend
from .weights import MODEL_ENDPOINTS, download_models, select_models


def example_scene() -> tuple[Scene, Event]:
    ego = Entity(
        "U0",
        "uav",
        np.array([0.0, 0.0, 1.5]),
        np.array([1.0, 0.0, 0.0]),
        np.eye(3) * 0.04,
        np.eye(3) * 0.001,
    )
    obstacle = Entity(
        "I0",
        "intruder",
        np.array([2.5, 0.0, 1.5]),
        np.array([-1.0, 0.0, 0.0]),
        np.eye(3) * 0.25,
        np.eye(3) * 0.01,
    )
    event = Event("intruder", ego.id, obstacle.id, 1.0)
    scene = Scene(
        0.0,
        {ego.id: ego, obstacle.id: obstacle},
        {ego.id: np.array([5.0, 0.0, 1.5])},
        events=(event,),
    )
    return scene, event


def probe(backend: TransformersBackend, endpoints: Sequence[str]) -> dict:
    scene, event = example_scene()
    outputs = {}
    for endpoint in endpoints:
        if endpoint == "local":
            raw = backend.complete_json(
                'Select a move. Return only {"action":"HOLD"} or {"action":"YIELD"}.',
                '{"id":"U0","intruder_ttc":1.0}',
                endpoint,
                max_new_tokens=32,
            )
            try:
                valid = json.loads(raw) in ({"action": "HOLD"}, {"action": "YIELD"})
            except (ValueError, RecursionError):
                valid = False
            result = {"raw": raw, "valid": valid}
        else:
            reply = backend.propose(scene, None if endpoint == "deliberative" else event, endpoint)
            result = {"reply": asdict(reply)}
        result["audit"] = backend.last_audit.as_dict()
        outputs[endpoint] = result
    return {"outputs": outputs, "metrics": backend.metrics()}


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("download", "check", "probe"))
    cli.add_argument("--config", type=Path, default=Path("configs/qwen.toml"))
    cli.add_argument(
        "--endpoint",
        choices=MODEL_ENDPOINTS,
        action="append",
        help="Select one or more roles. Defaults to all configured roles.",
    )
    cli.add_argument(
        "--path", type=Path, help="Override one selected role for offline check/probe."
    )
    cli.add_argument("--revision", help="Pin the Hub commit for a single checkpoint.")
    cli.add_argument("--out", type=Path, help="Also write the JSON report here.")
    return cli


def run(args: argparse.Namespace) -> dict:
    from ..config import load_config

    model = load_config(args.config).model
    if model.backend != "transformers":
        raise ValueError("the model configuration must select the transformers backend")
    if args.operation != "download" and args.revision:
        raise ValueError("--revision applies only to download")
    paths = select_models(model.models, args.endpoint)
    if args.path is not None:
        if args.operation == "download" or len(paths) != 1:
            raise ValueError("--path is an offline override for one --endpoint")
        paths[next(iter(paths))] = args.path
    if args.operation == "download":
        return {"checkpoints": download_models(paths, revision=args.revision)}
    backend = TransformersBackend(
        {k: str(p) for k, p in paths.items()},
        top_m=model.top_m,
        device_map=model.device_map,
        dtype=model.dtype,
        quantize=tuple(k for k in model.quantize if k in paths),
        grammar=model.grammar,
        salience=model.salience,
    )
    report = {"checkpoints": backend.preflight()}
    if args.operation == "probe":
        report.update(probe(backend, tuple(paths)))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    try:
        result = run(args)
        raw = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(raw + "\n", encoding="utf-8")
        print(raw)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
