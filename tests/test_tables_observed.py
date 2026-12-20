from __future__ import annotations

from math import sqrt
from pathlib import Path

import pytest

from cordon.experiments.statistics import summarize
from cordon.reporting.tables import observed_tables, render_tables
from cordon.storage import write_json, write_rows


def test_seed_paired_averages_do_not_pool_episodes(tmp_path: Path):
    rows = []
    for seed, scenario, results in [
        (1, "S1", [True, True]),
        (1, "S2", [False]),
        (2, "S1", [False]),
        (2, "S2", [True]),
    ]:
        for idx, success in enumerate(results):
            rows.append(
                {
                    "scenario": scenario,
                    "fault": "none",
                    "backend": "surrogate",
                    "n": 2,
                    "seed_group": seed,
                    "seed": seed * 10 + idx,
                    "variant": "cordon",
                    "outcome": "success" if success else "timeout",
                    "success": success,
                    "collision": False,
                    "dmin": seed * 0.2,
                    "goal_time": seed * 10 if success else None,
                }
            )
    write_rows(tmp_path / "main/episodes.csv", rows)
    write_json(tmp_path / "main/summary.json", summarize(rows))
    write_rows(
        tmp_path / "faults/episodes.csv",
        [
            {**r, "scenario": "S6", "fault": "outage" if r["scenario"] == "S2" else "none"}
            for r in rows
        ],
    )
    tables = observed_tables(tmp_path)
    assert set(tables) == {4, 5, 9}
    assert tables[4][0]["sr_pct_sd"] == pytest.approx(100 / sqrt(2))
    for number, key in [(4, "scenario"), (9, "fault")]:
        avg = tables[number][-1]
        assert avg[key] == "avg" and avg["sr_pct"] == 50
        assert avg["sr_pct_sd"] == avg["cr_pct_sd"] == 0
    assert tables[5][-1]["goal_s"] == 15
    assert tables[5][-1]["goal_s_sd"] == pytest.approx(10 / sqrt(2))


def test_event_routing_respects_faults_and_seed_groups(tmp_path: Path):
    def event(seed, kind, t, endpoint, fault="none", method="cordon"):
        return {
            "variant": method,
            "seed_group": seed,
            "kind": kind,
            "fault": fault,
            "endpoint": endpoint,
            "protect_ms": t,
            "budget_ms": t,
            "dmin_m": 0.4,
            "model_ms": t + 2 if endpoint else None,
        }

    events = [
        event(1, "intruder", 10, "remote"),
        event(1, "intruder", 20, "remote"),
        event(1, "intruder", 90, None),
        event(2, "intruder", 60, "onboard"),
        event(2, "intruder", 999, "onboard", "outage"),
        event(1, "link_loss", 40, None, "outage"),
        event(1, "link_loss", 999, "remote"),
        event(1, "peer", 999, "remote"),
        event(1, "intruder", 777, "remote", method="llm2swarm"),
    ]
    write_rows(tmp_path / "events/event_details.csv", events)
    tables = observed_tables(tmp_path)
    assert set(tables) == {7, 11}
    intruder, lost = tables[11]
    assert intruder["deadline_ms"] == 40
    assert intruder["remote_pct"] == pytest.approx(100 / 3)
    assert intruder["onboard_pct"] == 50
    assert intruder["hedge_pct"] == pytest.approx(100 / 6)
    assert lost["hedge_pct"] == 100 and lost["deadline_ms_sd"] is None
    by_kind = {r["kind"]: r for r in tables[7] if r["variant"] == "cordon"}
    assert by_kind["intruder"]["protection_ms"] == 50
    assert by_kind["link_loss"]["model_ms"] is None
    assert by_kind["link_loss"]["protection_ms"] == 40
    assert by_kind["avg"]["model_ms"] == 39.5


def test_partial_runs_sensitivity_and_backbones(tmp_path: Path):
    assert observed_tables(tmp_path) == {}
    calibration = [
        {
            "kind": "overall",
            "mode": "conformal",
            "coverage_pct": 87,
            "coverage_pct_sd": 0.4,
            "mean_magnitude": "inf",
            "q_hat": "inf",
        }
    ]
    write_rows(tmp_path / "splits/table8.csv", calibration)
    write_rows(
        tmp_path / "splits/sensitivity.csv",
        [
            {"alpha": 0.02, "epsilon": 0.05, "coverage_pct": 96, "coverage_pct_sd": 1.5},
            {"alpha": 0.10, "epsilon": 0.30, "coverage_pct": 90},
        ],
    )
    write_json(
        tmp_path / "sensitivity/a02_e05/summary.json",
        [{"variant": "cordon", "sr_pct": 50, "pi_pct": 7.5}],
    )
    folder = tmp_path / "backbones/custom"
    write_json(folder / "model.json", {"label": "Example / 1B"})
    write_rows(folder / "splits/table8.csv", calibration)
    write_json(
        folder / "study/summary.json",
        [
            {"variant": "cordon", "sr_pct": 66, "dmr_pct": 15, "invalid_pct": 0},
            {"variant": "no_grammar", "invalid_pct": 23, "invalid_pct_sd": 4},
            {"variant": "semfilter_llm", "sr_pct": 33, "dmr_pct": 88},
        ],
    )
    tables = observed_tables(tmp_path)
    assert set(tables) == {8, 13, 14}
    assert tables[8][0]["q_hat"] is None
    assert tables[8][0]["mean_magnitude"] is None
    model, baseline = tables[13]
    assert model["invalid_pct"] == 23 and model["invalid_pct_sd"] == 4
    assert model["coverage_pct"] == 87 and model["dmr_pct"] == 15
    assert baseline["dmr_pct"] is None and baseline["coverage_pct"] is None
    first, second = tables[14]
    assert first["coverage_pct"] == 90 and first["sr_pct"] is None
    assert second["coverage_pct_sd"] == 1.5 and second["pi_pct"] == 7.5
    assert len(render_tables(tables, tmp_path / "tables", "simulation")) == 9


def test_scale_reports_cordon_timings_only(tmp_path: Path):
    rows = [
        {"variant": "cordon", "n": 8, "sr_pct": 50, "plan_ms": 0.26, "filter_ms": 0.04},
        {"variant": "llm2swarm", "n": 8, "sr_pct": 55, "plan_ms": 0.3, "filter_ms": 0.05},
    ]
    write_json(tmp_path / "scale/summary.json", rows)
    write_json(
        tmp_path / "ablation/summary.json",
        [
            {"variant": "hedge_only", "sr_pct": 0, "dmr_pct": None},
        ],
    )
    tables = observed_tables(tmp_path)
    assert tables[6][0]["sr_pct"] == 0 and tables[6][0]["dmr_pct"] is None
    baseline, cordon = tables[12]
    assert baseline["plan_ms"] is baseline["filter_ms"] is None
    assert cordon["plan_ms"] == 0.26 and cordon["filter_ms"] == 0.04
