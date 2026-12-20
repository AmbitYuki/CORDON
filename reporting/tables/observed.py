from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from statistics import fmean, median, stdev

from cordon.experiments.statistics import METRICS
from cordon.storage import read_json

from .catalog import CATALOG
from .labels import DIMENSIONS, METHODS


EVENTS = ("gust_entry", "intruder", "cut_in", "gate_queue", "link_loss")
ENDPOINTS = ("remote", "onboard", "deliberative", "hedge")
EVENT_METRICS = {"protection_ms": "protect_ms", "model_ms": "model_ms", "dmin_m": "dmin_m"}
VARIANT_ORDER = {
    7: ("uavgent", "llm2swarm", "no_hedge", "no_reflex", "cordon"),
    9: (
        "llm_waypoints",
        "semfilter_llm",
        "uavgent",
        "llm2swarm",
        "no_floor",
        "no_onboard",
        "cordon",
    ),
    12: ("uavgent", "llm2swarm", "cordon"),
}
AXES = {
    "scenario": (*DIMENSIONS["scenario"], "avg"),
    "fault": (*DIMENSIONS["fault"], "avg"),
    "kind": (*EVENTS, "avg"),
}
SeedCells = dict[tuple[str, str, str], dict[str, list[float]]]


def _csv(path: Path) -> Iterator[dict]:
    if path.is_file():
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            yield from csv.DictReader(handle)


def _summary(folder: Path) -> list[dict]:
    path = folder / "summary.json"
    if not path.is_file():
        return []
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a study summary in {path}")
    return rows


def _number(value: object) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, str) and value.casefold() in {"true", "false"}:
        return float(value.casefold() == "true")
    number = float(value)
    return number if math.isfinite(number) else None


def _pairs(row: dict, metrics: Iterable[str]) -> dict:
    output = {}
    for field in metrics:
        value = _number(row.get(field))
        output[field] = value
        output[field + "_sd"] = _number(row.get(field + "_sd")) if value is not None else None
    return output


def _reduce(samples: Iterable[dict], metrics: Iterable[str]) -> dict:
    """Compute equally weighted seed means and sample SD for defined values."""
    records = list(samples)
    result = {}
    for field in metrics:
        values = [row[field] for row in records if row.get(field) is not None]
        result[field] = fmean(values) if values else None
        result[field + "_sd"] = stdev(values) if len(values) > 1 else None
    return result


def _cell_statistics(
    cells: SeedCells,
    axis: str,
    metrics: tuple[str, ...],
    known_cells: Iterable[tuple[str, str]] = (),
) -> list[dict]:
    by_condition = defaultdict(list)
    by_seed = defaultdict(list)
    conditions = defaultdict(set)
    for variant, condition in known_cells:
        if condition != "avg":
            conditions[variant].add(condition)
    for (variant, condition, seed), series in cells.items():
        means = {field: fmean(values) for field, values in series.items() if values}
        by_condition[variant, condition].append(means)
        by_seed[variant, seed].append(means)
        conditions[variant].add(condition)
    for (variant, _), records in by_seed.items():
        expected = len(conditions[variant])
        if expected < 2 or (axis != "kind" and len(records) != expected):
            continue
        seed_means = {}
        for field in metrics:
            values = [r[field] for r in records if field in r]
            if values:
                seed_means[field] = fmean(values)
        by_condition[variant, "avg"].append(seed_means)
    return [
        {"variant": variant, axis: condition, **_reduce(records, metrics)}
        for (variant, condition), records in by_condition.items()
    ]


def _comparisons(folder: Path, axis: str, metrics: tuple[str, ...]) -> list[dict]:
    """Use study summaries for cells, paired episode groups for horizontal averages."""
    cells: SeedCells = defaultdict(lambda: defaultdict(list))
    for row in _csv(folder / "episodes.csv"):
        key = row["variant"], row[axis], row["seed_group"]
        sample = cells[key]
        for name in metrics:
            field, multiplier = METRICS[name]
            if (value := _number(row.get(field))) is not None:
                sample[name].append(value * multiplier)
    rows = _summary(folder)
    present = {(r["variant"], r[axis]) for r in rows}
    for row in _cell_statistics(cells, axis, metrics, present):
        if (row["variant"], row[axis]) not in present:
            rows.append(row)
    return rows


def _study_rows(number: int, rows: list[dict]) -> list[dict]:
    spec = CATALOG[number]
    result = []
    for row in rows:
        dims = {field: row[field] for field in spec.dimensions}
        metrics = spec.metrics
        if number == 12:
            dims["n"] = int(dims["n"])
            if dims["variant"] != "cordon":
                metrics = metrics[:3]
        result.append({**dims, **_pairs(row, metrics)})
    return result


def _event_rows(folder: Path) -> tuple[list[dict], list[dict]]:
    cells: SeedCells = defaultdict(lambda: defaultdict(list))
    deadlines = defaultdict(list)
    routes = defaultdict(lambda: dict.fromkeys(ENDPOINTS, 0))
    for row in _csv(folder / "event_details.csv"):
        kind = row["kind"]
        if kind not in EVENTS or row["fault"] != ("outage" if kind == "link_loss" else "none"):
            continue
        variant, seed = row["variant"], row["seed_group"]
        sample = cells[variant, kind, seed]
        for metric, field in EVENT_METRICS.items():
            if (value := _number(row.get(field))) is not None:
                sample[metric].append(value)
        if variant == "cordon":
            endpoint = row.get("endpoint") or "hedge"
            if endpoint not in ENDPOINTS:
                raise ValueError(f"Unknown CORDON dispatch endpoint {endpoint!r}")
            routes[kind, seed][endpoint] += 1
            if (budget := _number(row.get("budget_ms"))) is not None:
                deadlines[kind, seed].append(budget)

    shares = defaultdict(list)
    for (kind, seed), counts in routes.items():
        budgets = deadlines[kind, seed]
        total = sum(counts.values())
        shares[kind].append(
            {
                "deadline_ms": median(budgets) if budgets else None,
                **{name + "_pct": 100 * count / total for name, count in counts.items()},
            }
        )
    dispatch = [
        {"kind": kind, **_reduce(items, CATALOG[11].metrics)} for kind, items in shares.items()
    ]
    return _cell_statistics(cells, "kind", CATALOG[7].metrics), dispatch


def _calibration(folder: Path) -> list[dict]:
    result = []
    for row in _csv(folder / "table8.csv"):
        metrics = CATALOG[8].metrics
        if row["mode"] != "conformal":
            metrics = metrics[:-1]
        result.append({"kind": row["kind"], "mode": row["mode"], **_pairs(row, metrics)})
    return result


def _select_variant(rows: list[dict], variant: str, folder: Path) -> dict:
    selected = [row for row in rows if row["variant"] == variant]
    if len(selected) > 1:
        raise ValueError(f"Ambiguous {variant} summary in {folder}")
    return selected[0] if selected else {}


def _backbones(root: Path) -> list[dict]:
    result = []
    for metadata in sorted(root.glob("*/model.json")):
        folder = metadata.parent
        label = read_json(metadata)["label"]
        study = _summary(folder / "study")
        calibration = _calibration(folder / "splits")
        coverage = next(
            (r for r in calibration if r["mode"] == "conformal" and r["kind"] == "overall"), {}
        )
        diagnostics = _select_variant(study, "no_grammar", folder)
        for variant in ("cordon", "semfilter_llm"):
            row = _select_variant(study, variant, folder)
            data = _pairs(row, ("sr_pct", "cr_pct"))
            if variant == "cordon":
                data.update(_pairs(row, ("dmr_pct",)))
                data.update(_pairs(diagnostics, ("invalid_pct",)))
                data.update(_pairs(coverage, ("coverage_pct",)))
            if any(value is not None for value in data.values()):
                result.append({"backbone": label, "variant": variant, **data})
    return result


def _sensitivity(root: Path) -> list[dict]:
    points = {}
    for row in _csv(root / "splits" / "sensitivity.csv"):
        alpha, epsilon = float(row["alpha"]), float(row["epsilon"])
        key = (round(100 * alpha), round(100 * epsilon))
        if key in points:
            raise ValueError(f"Duplicate risk grid point {key}")
        points[key] = {"alpha": alpha, "epsilon": epsilon, **_pairs(row, ("coverage_pct",))}
    for path in sorted((root / "sensitivity").glob("*/summary.json")):
        match = re.fullmatch(r"a(\d{2})_e(\d{2})", path.parent.name)
        if not match:
            continue
        a, e = map(int, match.groups())
        run = _select_variant(_summary(path.parent), "cordon", path.parent)
        if run:
            point = points.setdefault((a, e), {"alpha": a / 100, "epsilon": e / 100})
            point.update(_pairs(run, ("sr_pct", "pi_pct")))
    return [points[key] for key in sorted(points, reverse=True)]


def _ordered(number: int, rows: list[dict]) -> list[dict]:
    if number in {8, 13, 14}:
        return rows
    variants = VARIANT_ORDER.get(number, tuple(METHODS))

    def order(row: dict):
        key = []
        for field in CATALOG[number].dimensions:
            value = row[field]
            if field == "n":
                key.append(value)
            else:
                axis = variants if field == "variant" else AXES[field]
                key.append(axis.index(value) if value in axis else len(axis))
        return key

    return sorted(rows, key=order)


def observed_tables(root: Path) -> dict[int, list[dict]]:
    """Read completed stages of an experiment, keeping missing stages and cells absent."""
    root = Path(root)
    primary = _comparisons(root / "main", "scenario", CATALOG[4].metrics + CATALOG[5].metrics)
    faults = _comparisons(root / "faults", "fault", CATALOG[9].metrics)
    events, dispatch = _event_rows(root / "events")
    tables = {
        4: _study_rows(4, primary),
        5: _study_rows(5, primary),
        6: _study_rows(6, _summary(root / "ablation")),
        7: events,
        8: _calibration(root / "splits"),
        9: _study_rows(9, faults),
        11: dispatch,
        12: _study_rows(12, _summary(root / "scale")),
        13: _backbones(root / "backbones"),
        14: _sensitivity(root),
    }
    result = {}
    for number, rows in tables.items():
        spec = CATALOG[number]
        measured = [r for r in rows if any(r.get(field) is not None for field in spec.metrics)]
        if measured:
            result[number] = spec.normalize(_ordered(number, measured))
    return result
