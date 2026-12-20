from __future__ import annotations

import json
from dataclasses import replace
from math import inf

import pytest

from cordon.calibration import (
    Calibrator,
    Record,
    evaluate,
    fit,
    load_factors,
    load_records,
    order_statistic,
    save_factors,
    save_records,
    sensitivity,
)
from cordon.core import LATTICE, Proposal, Token


def demo() -> Proposal:
    probs = tuple(
        {1.6: 0.10, 1.7: 0.45, 1.8: 0.25, 1.9: 0.13, 2.0: 0.07}.get(x, 0.0) for x in LATTICE
    )
    return Proposal(Token("D2", 3, 1.7, "long", "heading", 1, "hard"), probs)


def sample(kind="intruder", seed=12, oracle=2.2, n=19):
    return [Record(kind, seed, index, demo(), oracle) for index in range(n)]


def test_figure_10_decoders_preserve_non_magnitude_slots():
    proposal = demo()
    for mode, expected in (("mode", 1.7), ("quantile", 1.9), ("conformal", 2.261)):
        decoded = Calibrator({"intruder": 1.19}, mode=mode)(proposal, "intruder")
        assert decoded.mag == pytest.approx(expected)
        assert replace(decoded, mag=proposal.token.mag) == proposal.token


def test_finite_sample_rank_at_transition():
    assert order_statistic([]) == inf
    assert order_statistic(range(1, 9), 0.1) == inf
    assert order_statistic(range(1, 10), 0.1) == 9
    assert order_statistic(range(1, 200 + 1), 0.1) == 181
    assert order_statistic(range(1, 100), 0.07) == 93
    assert order_statistic([1] * 8 + [inf]) == inf


def test_class_fit_uses_ratio_of_ordered_scenes_and_never_shrinks():
    records = sample("intruder") + sample("ground", oracle=1.0)
    factors = fit(records)
    assert factors["intruder"] == pytest.approx(2.2 / 1.9)
    assert factors["ground"] == pytest.approx(1.0 / 1.9)
    assert Calibrator(factors)(demo(), "ground").mag == 1.9
    assert Calibrator(factors)(demo(), "intruder").mag == pytest.approx(2.2)
    assert Calibrator({})(demo(), "building").mag == 1.9
    assert Calibrator({"intruder": inf})(demo(), "intruder").mag == inf


def test_nonfinite_cases_are_explicit_and_json_portable(tmp_path):
    records = sample(oracle=inf, n=3)
    factors = fit(records)
    save_records(tmp_path / "rows.json", records)
    save_factors(tmp_path / "factors.json", factors)
    assert load_records(tmp_path / "rows.json") == records
    assert load_factors(tmp_path / "factors.json") == factors
    assert json.loads((tmp_path / "factors.json").read_text()) == {"intruder": "inf"}
    report = evaluate(records, factors)
    json.dumps(report, allow_nan=False)
    row = report[-1]
    assert row["mean_ratio"] is None
    assert row["mean_magnitude"] == "inf"
    assert row["coverage"] == 0
    assert row["extended_coverage"] == 1
    assert row["infinite_predictions"] == row["unattainable"] == row["n"] == 3


def test_sensitivity_refits_every_grid_cell():
    train, test = sample(), sample(seed=22)
    grid = sensitivity(train, test)
    assert len(grid) == 16
    for cell in grid:
        factors = fit(train, cell["alpha"], cell["epsilon"])
        pooled = evaluate(test, factors, cell["epsilon"])[-1]
        assert pooled.items() <= cell.items()
    assert evaluate(test, fit(train))[-1]["coverage"] == 1.0


def test_duplicate_and_held_out_identity_checks():
    with pytest.raises(ValueError, match="duplicate"):
        fit(sample() + sample())
    with pytest.raises(ValueError, match="overlap"):
        sensitivity(sample(), sample())
    with pytest.raises(ValueError, match="missing"):
        evaluate(sample(), {"building": 1.03})
    with pytest.raises(ValueError, match="uncalibrated"):
        sensitivity(sample(), sample(kind="gust"))


@pytest.mark.parametrize("value", [-1.0, 0.0, float("nan")])
def test_invalid_nonconformity_values(value):
    with pytest.raises(ValueError):
        order_statistic([1, value])
    with pytest.raises(ValueError):
        Calibrator({"intruder": value})


def test_record_rejects_bad_samples():
    with pytest.raises(ValueError, match="law"):
        Record("intruder", 1, 1, replace(demo(), probs=(1.0,)), 1.0)
    with pytest.raises(ValueError, match="inconsistent"):
        Record("intruder", 1, 1, demo(), 1.0, trials=((1.0, -0.1),))
    with pytest.raises(ValueError, match="lattice"):
        Record("intruder", 1, 1, demo(), 1.03)
    with pytest.raises(ValueError, match="mode|decoder"):
        Calibrator({}, mode="other")
    with pytest.raises(ValueError, match="epsilon"):
        Calibrator({}, epsilon=1.0)
