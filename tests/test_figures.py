from __future__ import annotations

import re
from copy import deepcopy

import numpy as np
import pytest
from matplotlib import rcParams
from matplotlib.text import Text

from cordon.reporting import figures
from cordon.reporting.figures.design import number
from cordon.reporting.figures.outcomes import _averages
from cordon.reporting.tables import reported_tables


@pytest.fixture
def sparse_tables():
    metric = {"sr_pct": 0, "cr_pct": 0, "variant": "cordon"}
    return {
        4: [{**metric, "scenario": "S6"}],
        5: [{"scenario": "S6", "variant": "cordon", "dmin_m": None, "goal_s": None}],
        6: [{**metric, "dmr_pct": None}],
        7: [],
        8: [{"kind": "ground", "mode": "conformal", "coverage_pct": 100, "q_hat": 1.0}],
        9: [{**metric, "fault": "none"}],
        11: [{"kind": "intruder", "deadline_ms": None, "remote_pct": None, "hedge_pct": None}],
        12: [{**metric, "n": 4, "calls": 0, "plan_ms": None, "filter_ms": None}],
        13: [{**metric, "backbone": "Qwen2.5-7B / 1.5B", "invalid_pct": None, "dmr_pct": None}],
        14: [{"alpha": 0.1, "epsilon": 0.1, "coverage_pct": 100, "sr_pct": None, "pi_pct": None}],
    }


@pytest.fixture
def drawn(monkeypatch):
    seen = {}

    def capture(fig, index, dest):
        fig.canvas.draw()
        texts = [t.get_text() for t in fig.findobj(Text)]
        assert not any(re.search(r"\b(?:nan|inf)\b", txt.lower()) for txt in texts)
        seen[index] = texts
        fig.clear()
        return [dest / f"fig{index:02d}.png"]

    monkeypatch.setattr(figures, "save", capture)
    return seen


def test_all_paper_panels(tmp_path, drawn):
    tables = reported_tables()
    before = deepcopy(tables)
    output = figures.render_figures(tables, tmp_path, "reported")
    assert tables == before
    assert [p.stem for p in output] == [f"fig{i:02d}" for i in range(1, 12)]
    assert all("PAPER-REPORTED DATA" in drawn[i] for i in range(1, 10))
    assert all("SCHEMATIC    /    APPENDIX E" in drawn[i] for i in (10, 11))
    assert "+27.5 pp" in drawn[6]
    assert "1.9  ×  1.19  =  2.261" in drawn[10]
    assert "820 ms deadline" in drawn[11]


def test_incomplete_study(tmp_path, sparse_tables, drawn):
    figures.render_figures(sparse_tables, tmp_path, "smoke")
    assert "SMOKE TEST    /    SIMULATION" in drawn[1]
    assert "0.0" in drawn[1]
    assert "n/a" in drawn[2]
    assert "No observations" in drawn[3]
    assert "No positive observations" in drawn[5]
    assert "No complete observations" in drawn[6]
    assert drawn[9].count("No measurements") == 2


def test_partial_events_and_constant_percentages(tmp_path, drawn):
    rows = [{"variant": "cordon", "kind": "intruder", "protection_ms": None, "dmin_m": 0.0}]
    tables = {
        7: rows,
        11: [],
        12: [{"n": 8, "variant": "cordon", "calls": 1, "plan_ms": 0.45, "filter_ms": 0.021}],
    }
    figures.render_figures(tables, tmp_path, "simulation")
    assert sorted(drawn) == [3, 5, 10, 11]
    assert "SIMULATION" in drawn[3]
    assert "0.00" in drawn[3]


def test_numeric_data_and_incomplete_scenarios():
    assert all(np.isnan(number(v)) for v in (None, "", "—", np.inf, -np.inf, np.nan))
    assert number(0) == 0
    tables = reported_tables()
    filtered = {k: [r for r in tables[k] if r["scenario"] != "avg"] for k in (4, 5)}
    values = dict((name, sr) for name, sr, _, _ in _averages(filtered))
    assert values["cordon"] == pytest.approx(94.2, abs=0.1)
    del filtered[5][-1]
    assert len(list(_averages(filtered))) == len(values) - 1


def test_png_and_pdf_exports(tmp_path):
    folder = tmp_path / "plots"
    before = rcParams["axes.spines.left"]
    output = figures.render_figures({}, folder, "smoke")
    assert rcParams["axes.spines.left"] == before
    assert [p.name for p in output] == ["fig10.png", "fig10.pdf", "fig11.png", "fig11.pdf"]
    magic = {".png": b"\x89PNG\r\n\x1a\n", ".pdf": b"%PDF-"}
    for path in output:
        assert path.read_bytes().startswith(magic[path.suffix])
        assert path.stat().st_size > 10_000
