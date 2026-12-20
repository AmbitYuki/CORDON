from __future__ import annotations

from functools import partial
from pathlib import Path

from matplotlib import rc_context

from .comparisons import ablations, backbones, scenarios
from .design import STYLE, Tables, save
from .diagnostics import coverage, events, sensitivity
from .examples import compiler, parallel
from .outcomes import efficiency, scaling

__all__ = ["render_figures"]


def render_figures(tables: Tables, out: Path, source: str) -> list[Path]:
    """Render supported paper figures, including the two independent Appendix E examples."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    plots = (
        (1, tables.get(4), scenarios),
        (2, tables.get(6), ablations),
        (3, tables.get(7) or tables.get(11), events),
        (4, tables.get(8), coverage),
        (5, tables.get(12), scaling),
        (6, tables.get(4) and tables.get(5), efficiency),
        (7, tables.get(9), partial(scenarios, faults=True)),
        (8, tables.get(13), backbones),
        (9, tables.get(14), sensitivity),
        (10, True, compiler),
        (11, True, parallel),
    )
    files = []
    with rc_context(STYLE):
        for index, enabled, plot in plots:
            if enabled:
                files.extend(save(plot(tables, source), index, out))
    return files
