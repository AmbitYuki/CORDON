from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from statistics import mean

from ..calibration import (
    ProbeConfig,
    evaluate,
    fit,
    generate_records,
    save_factors,
    load_records,
    save_records,
    sensitivity,
)
from ..config import Config
from ..language import SurrogateBackend, TransformersBackend
from ..core import CLASSES
from ..storage import write_json, write_rows


def calibration_run(
    config: Config,
    out: Path,
    count: int = 200,
    rollouts: int = 10,
    seed: int = 30001,
    test_seed: int = 30002,
    alpha: float = 0.1,
    exhaustive: bool = False,
    *,
    backend=None,
    resume: bool = False,
):
    if seed == test_seed:
        raise ValueError("Test set requires a disjoint seed")
    if not 0 < alpha < 1 or min(count, rollouts) < 1:
        raise ValueError("Invalid alpha or calibration size")
    model = config.model.build() if backend is None else backend
    if isinstance(model, (SurrogateBackend, TransformersBackend)):
        model.grammar = config.model.grammar
        model.salience = config.model.salience
    probe = ProbeConfig()

    def split(root):
        data = []
        for kind in CLASSES:
            cache = out / "partitions" / f"{root}-{kind}.json"
            if resume and cache.exists():
                rows = load_records(cache)
                if len(rows) != count or any(
                    (r.kind, r.seed, r.index, r.rollouts) != (kind, root, i, rollouts)
                    for i, r in enumerate(rows)
                ):
                    raise ValueError(f"Unexpected calibration partition in {cache}")
            else:
                rows = generate_records(
                    model,
                    kind,
                    count,
                    root,
                    rollouts,
                    exhaustive=exhaustive,
                    geometry=config.geometry,
                    config=probe,
                )
                if resume:
                    save_records(cache, rows)
            data.extend(rows)
        return data

    calibration = split(seed)
    test = split(test_seed)
    factors = fit(calibration, alpha, config.model.epsilon)
    rows = evaluate(test, factors, config.model.epsilon)
    grid = sensitivity(calibration, test)
    save_records(out / "calibration.json", calibration)
    save_records(out / "heldout.json", test)
    save_factors(out / "factors.json", factors)
    write_rows(out / "coverage.csv", rows)
    write_rows(out / "sensitivity.csv", grid)
    all_records = calibration + test
    meta = {
        "backend": config.model.backend,
        "protocol": "planar_encounters",
        "probe": asdict(probe),
        "geometry": asdict(config.geometry),
        "seed": seed,
        "test_seed": test_seed,
        "per_class_per_split": count,
        "rollouts_per_candidate": rollouts,
        "alpha": alpha,
        "epsilon": config.model.epsilon,
        "exhaustive": exhaustive,
        "mean_candidates": mean(len(r.trials) for r in all_records),
        "rollouts": sum(len(r.trials) * r.rollouts for r in all_records),
        "observed_nonmonotone": sum(r.monotone is False for r in all_records),
        "factors": factors,
        "overall": [r for r in rows if r["kind"] == "overall"],
    }
    write_json(out / "report.json", meta)
    return meta
