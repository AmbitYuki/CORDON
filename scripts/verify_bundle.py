from __future__ import annotations

import csv
import math
import hashlib
from pathlib import Path

from cordon.experiments.episode import Episode
from cordon.experiments.replay import verify
from cordon.experiments.statistics import summarize
from cordon.experiments.study import Study
from cordon.reporting.tables import observed_tables, reported_tables
from cordon.storage import dump_json, read_json

ROOT = Path(__file__).resolve().parents[1] / "examples"


def check(ok, where):
    if not ok:
        raise ValueError(f"Bundle verification failed at {where}")


def check_report(folder: Path, source: str):
    index = read_json(folder / "provenance.json")
    check(index["source"] == source, folder)
    for relative in index["files"]:
        file = folder / relative
        check(file.is_file() and file.stat().st_size > 10, file)
    expected = reported_tables() if source == "reported" else observed_tables(folder)
    check(sorted(expected) == index["tables"], folder)
    for i, rows in expected.items():
        file = folder / "tables" / f"table{i:02d}.csv"
        with file.open(encoding="utf-8", newline="") as f:
            data = list(csv.DictReader(f))
        check(len(data) == len(rows), file)
        for actual, raw in zip(data, rows, strict=True):
            check(actual["source"] == source, file)
            for key, value in raw.items():
                if value is None:
                    check(actual[key] == "", file)
                elif isinstance(value, (float, int)):
                    check(math.isclose(float(actual[key]), value, abs_tol=1e-10), file)
                else:
                    check(actual[key] == value, file)
    return dict(
        figures=len(index["figures"]), tables=len(expected), rows=sum(map(len, expected.values()))
    )


def check_trials(folder: Path):
    total = 0
    for manifest in sorted(folder.rglob("manifest.json")):
        directory = manifest.parent
        data = read_json(manifest)
        digest = data.pop("digest")
        check(digest == hashlib.sha256(dump_json(data).encode()).hexdigest(), manifest)
        design = Study(**data["study"])
        rows = []
        for t in design.trials():
            path = directory / "trials" / f"{t.key}.json"
            record = read_json(path)
            check(record["key"] == t.key and record["digest"] == digest, path)
            rows.append(record["row"])
        check(summarize(rows) == read_json(directory / "summary.json"), directory)
        total += len(rows)
    return total


def main():
    report = {}
    for group, source, episodes in (
        ("reported", "reported", 0),
        ("smoke", "smoke", 149),
        ("case", "simulation", 66),
    ):
        directory = ROOT / group
        summary = check_report(directory, source)
        summary["episodes"] = check_trials(directory)
        check(summary["episodes"] == episodes, directory)
        report[group] = summary
    check(report["reported"]["figures"] == 11 and report["reported"]["tables"] == 14, ROOT)
    inference = ROOT / "inference"
    for name, size in (("qwen05", "0.5B"), ("qwen15", "1.5B")):
        audit = read_json(inference / f"{name}.json")
        model = audit["checkpoints"]["onboard"]
        dist = audit["outputs"]["onboard"]["audit"]["laws"]["I0"]
        check(model["model"] == f"Qwen2.5-{size}-Instruct" and len(model["revision"]) == 40, name)
        check(len(dist) == 21 and min(dist) >= 0 and math.isclose(sum(dist), 1), name)
        report[name] = {"model": model["model"], "maximum": max(dist)}
    report["replay"] = verify(Episode.load(inference / "flight"))
    print(dump_json(report, pretty=True))


if __name__ == "__main__":
    main()
