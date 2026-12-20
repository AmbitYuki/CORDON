from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cordon.config import ABLATIONS, MAIN, load_config
from cordon.experiments.study import Study, run_study
from cordon.paper.cli import main, parser, run
from cordon.paper.design import MODELS, PROFILES, base_config, grid_id, select
from cordon.paper.pipeline import execute
from cordon.paper.publish import publish
from cordon.reporting.tables import observed_tables
from cordon.storage import read_json, write_json


def test_plans_do_not_load_weights(tmp_path):
    args = parser().parse_args(
        ["--profile", "paper", "--download", "--dry-run", "--out", str(tmp_path / "audit")]
    )
    plan = run(args)
    assert not (tmp_path / "audit").exists()
    assert plan["total_episodes"] == 31600
    assert {k: v["episodes"] for k, v in plan["runs"].items()} == dict(
        main=9600,
        ablation=3600,
        faults=8400,
        events=2000,
        scale=3000,
        sensitivity=3200,
        backbones=1800,
    )
    assert plan["training_steps"] == {"gcbf_plus": 2_000_000, "macpo": 10_000_000}
    assert plan["calibration_scenes_per_model"] == 12000
    args.backbones = list(MODELS)
    assert run(args)["total_episodes"] == 32800


@pytest.mark.parametrize("name,total", [("case", 66), ("smoke", 149), ("pilot", 298)])
def test_reduced_design(name, total, tmp_path):
    profile = PROFILES[name]
    cfg = base_config(profile, None, tmp_path, "cpu")
    plan = select(profile, ["all"], None, cfg)
    assert plan["total_episodes"] == total
    assert len(MAIN) == 8 and plan["runs"]["main"]["design"]["variants"] == MAIN
    assert len(ABLATIONS) == 18 and plan["runs"]["ablation"]["design"]["variants"] == ABLATIONS
    assert plan["backbones"] == ()
    assert select(profile, ["ablation"], None, cfg)["stages"] == ("calibration", "ablation")
    assert select(profile, ["main"], None, cfg)["stages"] == ("train", "calibration", "main")
    assert grid_id(0.02, 0.05) == "a02_e05"


def test_reject_ambiguous_modes(tmp_path):
    assert main(["--reported", "--download"]) == 2
    assert main(["--stages", "all", "train", "--dry-run"]) == 2
    assert main(["--render-only", "--out", str(tmp_path)]) == 2
    assert (
        main(
            [
                "--profile",
                "paper",
                "--config",
                str(Path(__file__).parents[1] / "configs/quick.toml"),
                "--dry-run",
            ]
        )
        == 2
    )
    assert (
        main(
            [
                "--qwen-demo",
                "--config",
                str(Path(__file__).parents[1] / "configs/quick.toml"),
                "--out",
                str(tmp_path),
            ]
        )
        == 2
    )
    assert main(["--profile", "paper", "--out", str(tmp_path), "--workers", "2"]) == 2
    with pytest.raises(ValueError, match="distinct"):
        select(PROFILES["paper"], ["backbones"], ["qwen", "qwen"], load_config())


def test_missing_model_fails_closed(tmp_path):
    profile = PROFILES["smoke"]
    cfg = base_config(profile, None, tmp_path, "cpu")
    endpoints = {k: str(tmp_path / "unavailable") for k in ("onboard", "deliberative", "remote")}
    cfg = replace(cfg, model=replace(cfg.model, backend="transformers", models=endpoints))
    plan = select(profile, ["calibration"], None, cfg)
    with pytest.raises(RuntimeError, match="preflight"):
        execute(profile, cfg, plan, tmp_path, 1, False)
    assert not (tmp_path / "splits").exists()


def test_full_path_for_a_small_cell(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    folder = tmp_path / "example"
    profile = replace(PROFILES["smoke"], per_class=3, rollouts=1, gcbf_steps=4, macpo_steps=4)
    cfg = base_config(profile, None, folder, "cpu")
    monkeypatch.setattr(
        type(profile),
        "study",
        lambda self, stage: Study(
            scenarios=("S6",), variants=MAIN, sizes=(2,), seconds=0.15, bootstrap=0
        ),
    )
    plan = select(profile, ["main"], None, cfg)
    execute(profile, cfg, plan, folder, 1, False)
    weights = folder / "checkpoints/macpo.pt"
    assert weights.is_file()
    checkpoints = [weights, *list((folder / "main/trials").glob("*.json"))]
    stamps = [f.stat().st_mtime_ns for f in checkpoints]
    execute(profile, cfg, plan, folder, 1, False)
    assert stamps == [f.stat().st_mtime_ns for f in checkpoints]
    table = observed_tables(folder)
    assert set(table) == {4, 5, 8, 14}
    assert {r["variant"] for r in table[4]} == set(MAIN)
    assert all(r["goal_s"] is None for r in table[5])
    assert all(r["sr_pct"] is None for r in table[14])
    assert read_json(folder / "main/manifest.json")["artifacts"].keys() == {"gcbf_plus", "macpo"}
    with pytest.raises(ValueError, match="Incompatible"):
        execute(replace(profile, per_class=7), cfg, plan, folder, 1, False)
    with pytest.raises(ValueError, match="separate"):
        publish(folder, reported=True)


def test_report_source_isolation(tmp_path):
    profile = PROFILES["smoke"]
    cfg = base_config(profile, None, tmp_path, "cpu")
    write_json(tmp_path / "provenance.json", {"source": "reported"})
    with pytest.raises(ValueError, match="different folder"):
        execute(profile, cfg, select(profile, ["calibration"], None, cfg), tmp_path, 1, False)


def test_event_windows_and_cache(tmp_path):
    cfg = load_config()
    study = Study(scenarios=("S6",), sizes=(2,), seconds=1.5, events=True, timing=True, bootstrap=0)
    first = run_study(cfg, study, tmp_path)
    assert first[0]["plan_ms"] > 0 and first[0]["filter_ms"] > 0
    record = read_json(next((tmp_path / "trials").glob("*.json")))
    assert record["row"]["_events"]
    assert all(isinstance(row["dmin_m"], float) for row in record["row"]["_events"])
    details = tmp_path / "event_details.csv"
    snapshot = details.read_bytes()
    assert first == run_study(cfg, study, tmp_path)
    assert details.read_bytes() == snapshot
