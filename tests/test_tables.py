from __future__ import annotations

import csv
from pathlib import Path

import pytest

from cordon.reporting.tables import render_tables, reported_tables


def test_reported_catalog_and_masked_entries():
    tables = reported_tables()
    assert list(tables) == list(range(1, 15))
    assert list(map(len, tables.values())) == [16, 5, 6, 56, 56, 18, 30, 21, 49, 8, 5, 15, 10, 16]
    assert (
        sum(
            key.endswith("_sd") and value is not None
            for rows in tables.values()
            for row in rows
            for key, value in row.items()
        )
        == 821
    )
    assert tables[4][-1] == {
        "variant": "cordon",
        "scenario": "avg",
        "sr_pct": 94.2,
        "sr_pct_sd": 1.0,
        "cr_pct": 0.2,
        "cr_pct_sd": 0.2,
    }
    assert tables[6][1]["dmr_pct"] is None
    lost = next(r for r in tables[7] if r["variant"] == "no_reflex" and r["kind"] == "link_loss")
    assert lost["model_ms"] is None and lost["protection_ms"] == 59
    assert tables[10][3]["prompt_tokens"] is None
    assert tables[10][3]["median_ms"] == 59
    assert all(r["q_hat"] is None for r in tables[8] if r["mode"] != "conformal")
    tables[4][-1].clear()
    assert reported_tables()[4][-1]["sr_pct"] == 94.2


def test_independent_cross_table_references():
    tables = reported_tables()
    mixed = next(r for r in tables[4] if r["scenario"] == "S6" and r["variant"] == "cordon")
    default = next(r for r in tables[14] if r["alpha"] == r["epsilon"] == 0.1)
    matching = [r for r in tables[12] if r["n"] == 8 and r["variant"] == "cordon"]
    for row in [tables[6][0], default, *matching]:
        assert (row["sr_pct"], row["sr_pct_sd"]) == (mixed["sr_pct"], mixed["sr_pct_sd"])
    assert default["coverage_pct"] == tables[8][-1]["coverage_pct"] == 90.4
    assert default["pi_pct"] == tables[6][0]["pi_pct"] == 12.4
    for row in tables[11]:
        assert sum(v for k, v in row.items() if k.endswith("_pct")) == pytest.approx(100)


def test_export_reported_tables(tmp_path: Path):
    tables = reported_tables()
    files = render_tables(tables, tmp_path, "reported")
    assert len(files) == len(set(files)) == 42
    for number, rows in tables.items():
        file = tmp_path / f"table{number:02d}"
        with file.with_suffix(".csv").open(encoding="utf-8", newline="") as handle:
            saved = list(csv.DictReader(handle))
        assert len(saved) == len(rows)
        for record, original in zip(saved, rows, strict=True):
            assert record.pop("source") == "reported"
            assert record == {
                key: "" if value is None else str(value) for key, value in original.items()
            }
        md = file.with_suffix(".md").read_text(encoding="utf-8")
        tex = file.with_suffix(".tex").read_text(encoding="utf-8")
        assert f"# Table {number} " in md and "Paper-reported" in md
        assert rf"\label{{tab:cordon:reported:{number:02d}}}" in tex
        assert tex.count(r"\begin{tabular}") == tex.count(r"\end{tabular}") > 0
    assert "**94.2 ± 1.0**" in (tmp_path / "table04.md").read_text(encoding="utf-8")


def test_partial_table_without_sd_or_successes(tmp_path: Path):
    rows = [
        {"variant": "test_a&b|c", "scenario": "S1", "dmin_m": 0.0},
        {"variant": "cordon", "scenario": "S2", "dmin_m": 0.00022},
    ]
    assert len(render_tables({5: rows, 7: []}, tmp_path, "smoke")) == 3
    md = (tmp_path / "table05.md").read_text(encoding="utf-8")
    tex = (tmp_path / "table05.tex").read_text(encoding="utf-8")
    assert r"test\_a&amp;b\|c" in md
    assert r"test\_a\&b\textbar{}c" in tex
    assert "Smoke test only" in md and "Average" not in md
    assert "0.00 | —" in md and "0.00022" in md
    assert "±" not in md and "None" not in md
    assert not (tmp_path / "table07.csv").exists()


@pytest.mark.parametrize(
    ("source", "rows", "message"),
    [
        ("other", [{}], "Unknown table source"),
        ("simulation", [{"source": "reported"}], "Mixed data"),
        ("simulation", [{"variant": "cordon"}] * 2, "Duplicate row"),
        ("simulation", [{"variant": "cordon", "pi_pct": float("nan")}], "Non-finite"),
        ("smoke", [{"variant": "cordon", "goal_s_sd": 0.1}], "without a mean"),
    ],
)
def test_invalid_export_is_rejected(tmp_path: Path, source, rows, message):
    with pytest.raises(ValueError, match=message):
        render_tables({6: rows}, tmp_path, source)
    assert not list(tmp_path.iterdir())


def test_paper_settings_cannot_be_labeled_as_observed(tmp_path: Path):
    with pytest.raises(ValueError, match="reported source"):
        render_tables({10: reported_tables()[10]}, tmp_path, "simulation")
