from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from statistics import mean, stdev
from typing import Iterable

import numpy as np


METRICS = {
    "sr_pct": ("success", 100.0),
    "cr_pct": ("collision", 100.0),
    "dmin_m": ("dmin", 1.0),
    "goal_s": ("goal_time", 1.0),
    "pi_pct": ("pi", 1.0),
    "dmr_pct": ("dmr", 100.0),
    "fv": ("fv", 1.0),
    "plan_ms": ("plan_ms", 1.0),
    "filter_ms": ("filter_ms", 1.0),
    "invalid_pct": ("invalid_rate", 100.0),
    "inference_ms": ("mean_inference_ms", 1.0),
    "protection_ms": ("mean_protection_ms", 1.0),
    "model_ms": ("mean_model_ms", 1.0),
    "calls": ("calls", 1.0),
    "events": ("events", 1.0),
    "plan_failures": ("plan_failures", 1.0),
    "infeasible_filters": ("infeasible_filters", 1.0),
    "unprotected": ("unprotected", 1.0),
}
DESIGN = ("scenario", "n", "fault", "backend")


def _by(rows: Iterable[dict], keys: tuple[str, ...]):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return grouped


def summarize(rows: list[dict]):
    """Aggregate within each seed first, then report sample SD across seeds."""
    outputs = []
    fields = DESIGN + ("variant",)
    for cell, group in sorted(_by(rows, fields).items()):
        seeds = _by(group, ("seed_group",))
        base = dict(
            zip(fields, cell, strict=True),
            episodes=len(group),
            groups=len(seeds),
            timeouts=sum(r["outcome"] == "timeout" for r in group),
        )
        for name, (key, factor) in METRICS.items():
            values = []
            for sample in seeds.values():
                if key == "invalid_rate" and all("generated_replies" in row for row in sample):
                    total = sum(row["generated_replies"] for row in sample)
                    if total:
                        values.append(100.0 * sum(row["invalid_replies"] for row in sample) / total)
                    continue
                finite = [float(r[key]) * factor for r in sample if r.get(key) is not None]
                if finite:
                    values.append(mean(finite))
            base[name] = mean(values) if values else None
            base[name + "_sd"] = stdev(values) if len(values) > 1 else None
            base[name + "_groups"] = len(values)
        outputs.append(base)
    return outputs


def paired_bootstrap(difference: np.ndarray, resamples: int, seed: int = 0):
    """Paired percentile CI and a two-sided, null-centered bootstrap test."""
    diff = np.asarray(difference, dtype=float)
    if diff.ndim != 1 or diff.size < 2 or resamples <= 0 or not np.all(np.isfinite(diff)):
        raise ValueError(
            "At least two complete finite pairs and a positive resample count required"
        )
    rng = np.random.default_rng(seed)
    effect = float(diff.mean())
    distribution = np.empty(resamples)
    for k in range(0, resamples, 512):
        segment = distribution[k : k + 512]
        draws = rng.integers(0, diff.size, size=(segment.size, diff.size))
        segment[:] = diff[draws].mean(axis=1)
    low, high = np.quantile(distribution, [0.025, 0.975])
    exceed = np.count_nonzero(np.abs(distribution - effect) >= abs(effect) - 1e-12)
    return {
        "delta": effect,
        "ci_low": float(low),
        "ci_high": float(high),
        "p": float((1 + exceed) / (resamples + 1)) if np.ptp(diff) > 0 else None,
        "pairs": len(diff),
        "resamples": resamples,
    }


def compare(rows: list[dict], resamples: int = 10000, seed: int = 0):
    result = []
    if resamples <= 0:
        return result
    for cell, group in sorted(_by(rows, DESIGN).items()):
        data = {}
        for row in group:
            pair = (row["seed_group"], row["seed"])
            subset = data.setdefault(row["variant"], {})
            if pair in subset:
                raise ValueError("Duplicate paired trial")
            subset[pair] = row
        for a, b in combinations(sorted(data, key=lambda label: (label != "cordon", label)), 2):
            if "cordon" in data and a != "cordon":
                continue
            if data[a].keys() != data[b].keys():
                raise ValueError("All variants must use identical episode seeds")
            for metric in ("sr_pct", "cr_pct", "dmin_m", "goal_s", "pi_pct", "fv"):
                key, mult = METRICS[metric]
                diffs = [
                    (float(data[a][k][key]) - float(data[b][k][key])) * mult
                    for k in sorted(data[a])
                    if None not in (data[a][k][key], data[b][k][key])
                ]
                if len(diffs) >= 2:
                    result.append(
                        {
                            **dict(zip(DESIGN, cell, strict=True)),
                            "a": a,
                            "b": b,
                            "metric": metric,
                            **paired_bootstrap(np.array(diffs), resamples, seed),
                        }
                    )
    return result
