from pathlib import Path

import numpy as np
import pytest

from cordon.config import load_config
from cordon.experiments.statistics import compare, paired_bootstrap, summarize
from cordon.experiments.study import Study, run_study

ROOT = Path(__file__).resolve().parents[1]


def sample(variant, seed, group, success=True):
    return {
        "scenario": "S1",
        "variant": variant,
        "seed": seed,
        "seed_group": group,
        "n": 5,
        "fault": "none",
        "backend": "surrogate",
        "success": success,
        "outcome": "success" if success else "timeout",
        "goal_time": 3 if success else None,
        "collision": False,
        "dmin": 0.35,
        "pi": 2 if success else None,
        "fv": 0,
    }


def test_seed_first_aggregation():
    rows = [sample("cordon", 1, 1), sample("cordon", 2, 1), sample("cordon", 3, 2, False)]
    cell = summarize(rows)[0]
    assert cell["sr_pct"] == 50.0
    assert cell["sr_pct_sd"] == pytest.approx(np.sqrt(5000))
    assert cell["goal_s"] == 3 and cell["goal_s_groups"] == 1
    assert cell["dmr_pct"] is None
    assert cell["timeouts"] == 1


def test_pairing_and_reproducibility():
    rows = [
        sample("cordon", 1, 1),
        sample("cordon", 2, 1),
        sample("mpc_cbf", 2, 1, False),
        sample("mpc_cbf", 1, 1),
    ]
    results = compare(rows, 500)
    assert results == compare(rows[::-1], 500)
    assert results[0]["delta"] == 50
    assert not any(r["metric"] == "goal_s" for r in results)
    with pytest.raises(ValueError, match="identical"):
        compare(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        compare([*rows, rows[0]])
    assert paired_bootstrap(np.zeros(4), 100)["p"] is None


def test_paper_trial_counts():
    design = Study.load(ROOT / "configs/studies/main.toml")
    trials = list(design.trials())
    assert len(trials) == 9600
    for method in design.variants:
        sample_seeds = {r.seed for r in trials if r.variant == method}
        assert len(sample_seeds) == 200
        assert sample_seeds == {r.seed for r in trials if r.variant == "cordon"}


def test_resume_and_manifest(tmp_path):
    cfg = load_config(ROOT / "configs/quick.toml")
    study = Study(("S1",), ("cordon", "floor"), (9, 10), seconds=0.1, bootstrap=100)
    stats = run_study(cfg, study, tmp_path, workers=2)
    stamps = {p: p.stat().st_mtime_ns for p in (tmp_path / "trials").glob("*.json")}
    assert len(stamps) == 4
    assert stats == run_study(cfg, study, tmp_path)
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in stamps.items())
    with pytest.raises(ValueError, match="changed"):
        run_study(load_config(), study, tmp_path)


def test_malformed_design(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("[study]\nsizes=[0,5]")
    with pytest.raises(ValueError, match="default sizes"):
        Study.load(path)
