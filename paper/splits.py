from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from cordon.config import load_config
from cordon.experiments.calibrate import calibration_run
from cordon.storage import atomic_text, dump_json, write_json, write_rows

METRICS = (
    "coverage",
    "coverage_pct",
    "extended_coverage",
    "mean_magnitude",
    "mean_ratio",
    "unattainable",
    "infinite_predictions",
    "q_hat",
)


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            {
                k: v if k in {"kind", "mode"} else (float(v) if v else None)
                for k, v in record.items()
            }
            for record in csv.DictReader(handle)
        ]


def _annotate(rows: list[dict], split: int, meta: dict, include_factors: bool) -> list[dict]:
    labels = {"split": split, "seed": meta["seed"], "test_seed": meta["test_seed"]}
    factors = meta["factors"]
    annotated = []
    for row in rows:
        factor = None
        if include_factors and row["mode"] == "conformal":
            if row["kind"] == "overall":
                factor = mean(map(float, factors.values()))
            else:
                factor = float(factors[row["kind"]])
        annotated.append(
            {
                **labels,
                **row,
                "n": int(row["n"]),
                "coverage_pct": 100 * row["coverage"],
                "q_hat": factor,
            }
        )
    return annotated


def _run_one(
    task: tuple[int, argparse.Namespace], backend=None
) -> tuple[dict, list[dict], list[dict]]:
    index, args = task
    config = getattr(args, "resolved", None) or load_config(args.config)
    seed = args.seed + 2 * index
    directory = args.out / f"split_{index + 1:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    if args.compact and any((directory / k).exists() for k in ("calibration.json", "heldout.json")):
        raise ValueError("use a fresh output directory for a compact run")
    with TemporaryDirectory(dir=directory) as tmp:
        work = Path(tmp) if args.compact else directory
        meta = calibration_run(
            config,
            work,
            count=args.count,
            rollouts=args.rollouts,
            seed=seed,
            test_seed=seed + 1,
            alpha=args.alpha,
            exhaustive=args.exhaustive,
            backend=backend,
            resume=getattr(args, "resume", False),
        )
        results = _annotate(_read(work / "coverage.csv"), index + 1, meta, True)
        grid = _annotate(_read(work / "sensitivity.csv"), index + 1, meta, False)
        if args.compact:
            for name in ("coverage.csv", "sensitivity.csv", "factors.json", "report.json"):
                atomic_text(directory / name, (work / name).read_text(encoding="utf-8"))
    return meta, results, grid


def summarize(rows: list[dict], keys: tuple[str, ...], splits: int) -> list[dict]:
    """Equal-weight split means and sample SD, retaining undefined or unbounded quantities."""
    cells: dict[tuple, list[dict]] = {}
    for row in rows:
        cells.setdefault(tuple(row[key] for key in keys), []).append(row)
    output = []
    for key, cell in cells.items():
        if sorted(r["split"] for r in cell) != list(range(1, splits + 1)):
            raise ValueError("each group must contain all independent splits exactly once")
        if len({r["n"] for r in cell}) != 1:
            raise ValueError("fold size changed unexpectedly")
        values = dict(zip(keys, key, strict=True))
        values.update(splits=splits, n_per_split=cell[0]["n"])
        for name in METRICS:
            if name == "q_hat" and "alpha" in keys:
                continue
            series = [r[name] for r in cell if r[name] is not None]
            complete = len(series) == splits
            finite = complete and all(map(math.isfinite, series))
            values[name] = mean(series) if complete else None
            values[name + "_sd"] = stdev(series) if finite and splits > 1 else None
        output.append(values)
    return output


def run(args: argparse.Namespace, *, backend=None) -> dict:
    if min(args.count, args.rollouts, args.workers, args.splits) < 1 or args.seed < 0:
        raise ValueError("counts must be positive; seed must be non-negative")
    if not 0 < args.alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    tasks = [(i, args) for i in range(args.splits)]
    if args.workers == 1:
        outputs = [_run_one(task, backend) for task in tasks]
    else:
        if backend is not None or load_config(args.config).model.backend == "transformers":
            raise ValueError("Use one worker with real model weights")
        with ProcessPoolExecutor(max_workers=min(args.workers, args.splits)) as pool:
            outputs = list(pool.map(_run_one, tasks))
    rows = [row for _, detail, _ in outputs for row in detail]
    grid = [row for _, _, cells in outputs for row in cells]
    table = summarize(rows, ("kind", "mode"), args.splits)
    sensitivity = summarize(grid, ("alpha", "epsilon", "target"), args.splits)
    write_rows(args.out / "splits.csv", rows)
    write_rows(args.out / "table8.csv", table)
    write_rows(args.out / "sensitivity.csv", sensitivity)
    meta = {
        "splits": args.splits,
        "per_class": args.count,
        "alpha": args.alpha,
        "epsilon": outputs[0][0]["epsilon"],
        "exhaustive": args.exhaustive,
        "compact": args.compact,
        "backend": outputs[0][0]["backend"],
        "protocol": outputs[0][0]["protocol"],
        "seeds": [[m["seed"], m["test_seed"]] for m, _, _ in outputs],
        "rollouts_per_candidate": args.rollouts,
        "total_rollouts": sum(m["rollouts"] for m, _, _ in outputs),
        "nonmonotone_observed": sum(m["observed_nonmonotone"] for m, _, _ in outputs),
        "overall": [row for row in table if row["kind"] == "overall"],
    }
    write_json(args.out / "summary.json", meta)
    return meta


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Repeated, disjoint Table 8 calibration experiments.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--count", type=int, default=200, help="Scenes per class in each partition")
    p.add_argument("--rollouts", type=int, default=10)
    p.add_argument("--seed", type=int, default=30001, help="First calibration seed")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--exhaustive", action="store_true", help="Score all 21 magnitudes")
    p.add_argument("--compact", action="store_true", help="Keep split reports without raw labels")
    return p


if __name__ == "__main__":
    print(dump_json(run(parser().parse_args()), pretty=True))
