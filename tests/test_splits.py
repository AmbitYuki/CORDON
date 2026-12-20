from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_script(out: Path, *flags: str):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    process = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "calibration_splits.py"),
            "--out",
            str(out),
            "--splits",
            "2",
            "--count",
            "2",
            "--rollouts",
            "1",
            "--seed",
            "890",
            "--workers",
            "2",
            *flags,
        ],
        cwd=out.parent,
        env=env,
        check=True,
        text=True,
        capture_output=True,
        timeout=90,
    )
    return json.loads(process.stdout)


def read_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_repeated_calibration_and_small_sample_limits(tmp_path):
    root = tmp_path / "folds"
    report = run_script(root, "--compact")
    assert report["seeds"] == [[890, 891], [892, 893]]
    assert not (root / "split_01" / "heldout.json").exists()
    assert (root / "split_02" / "factors.json").is_file()
    assert len(read_rows(root / "table8.csv")) == 21
    assert len(read_rows(root / "sensitivity.csv")) == 16
    detail = read_rows(root / "splits.csv")
    assert len(detail) == 42
    rows = {r["mode"]: r for r in report["overall"]}
    assert rows["conformal"]["q_hat"] == "inf"
    assert rows["conformal"]["q_hat_sd"] is None
    assert rows["mode"]["n_per_split"] == 12
    values = [
        float(r["coverage"]) for r in detail if r["kind"] == "overall" and r["mode"] == "mode"
    ]
    assert rows["mode"]["coverage"] == pytest.approx(mean(values))
    assert rows["mode"]["coverage_sd"] == pytest.approx(stdev(values))
