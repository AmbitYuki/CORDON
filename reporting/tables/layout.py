from __future__ import annotations

from dataclasses import dataclass

from .catalog import CATALOG
from .labels import COLUMNS, METRIC_TITLES, dimension_label

INTEGER_METRICS = frozenset(
    {
        "protection_ms",
        "model_ms",
        "deadline_ms",
        "prompt_tokens",
        "output_tokens",
        "median_ms",
        "p95_ms",
        "tokens_s",
        "calls",
    }
)
TWO_DECIMAL_METRICS = frozenset(
    {
        "dmin_m",
        "mean_ratio",
        "mean_magnitude",
        "q_hat",
        "fv",
        "building",
        "ground",
        "intruder",
        "gate",
        "gust",
    }
)
HIGHER_IS_BETTER = frozenset({"sr_pct", "dmin_m"})
MATRIX_TABLES = frozenset({4, 5, 7, 9, 14})


@dataclass(frozen=True)
class Cell:
    text: str
    rank: int = 0


@dataclass
class Panel:
    heading: str
    columns: list[str]
    rows: list[list[Cell]]
    label_count: int

    @property
    def alignment(self) -> str:
        return "l" * self.label_count + "r" * (len(self.columns) - self.label_count)


def _format_number(metric: str, value: float, reported: bool) -> str:
    if metric in TWO_DECIMAL_METRICS:
        places = 2
    elif metric in INTEGER_METRICS and reported:
        places = 0
    else:
        places = 1
    if not reported and metric in {"plan_ms", "filter_ms"}:
        places = 3
    if value != 0 and round(value, places) == 0:
        return f"{value:.2g}"
    return f"{value:.{places}f}"


def _measurements(metric: str, rows: list[dict], reported: bool, compare: bool) -> list[Cell]:
    """Rank displayed means, retaining ties and leaving missing entries unranked."""
    means = [
        None if row.get(metric) is None else _format_number(metric, row[metric], reported)
        for row in rows
    ]
    ranks = {}
    if compare:
        distinct = sorted(
            {v for v in means if v is not None}, key=float, reverse=metric in HIGHER_IS_BETTER
        )
        if len(distinct) > 1:
            ranks = {v: i for i, v in enumerate(distinct[:2], 1)}
    result = []
    for mean, row in zip(means, rows, strict=True):
        sd = row.get(metric + "_sd")
        if mean is None:
            result.append(Cell("—"))
        elif sd is None:
            result.append(Cell(mean, ranks.get(mean, 0)))
        else:
            spread = _format_number(metric, sd, reported)
            result.append(Cell(f"{mean} ± {spread}", ranks.get(mean, 0)))
    return result


def _matrix(number: int, rows: list[dict], reported: bool) -> list[Panel]:
    spec = CATALOG[number]
    row_field, col_field = spec.dimensions
    lookup = {(r[row_field], r[col_field]): r for r in rows}
    row_keys = list(dict.fromkeys(r[row_field] for r in rows))
    col_keys = list(dict.fromkeys(r[col_field] for r in rows))
    if "avg" in col_keys:
        col_keys.remove("avg")
        col_keys.append("avg")
    headers = [COLUMNS[row_field]] + [dimension_label(col_field, v, number) for v in col_keys]
    panels = []
    for metric in spec.metrics:
        body = [[Cell(dimension_label(row_field, key, number))] for key in row_keys]
        for col in col_keys:
            records = [lookup.get((key, col), {}) for key in row_keys]
            values = _measurements(metric, records, reported, compare=number != 14)
            for row, cell in zip(body, values, strict=True):
                row.append(cell)
        panels.append(Panel(METRIC_TITLES[metric], headers, body, 1))
    return panels


def _flat(
    number: int,
    rows: list[dict],
    reported: bool,
    title: str = "",
    dimensions: tuple[str, ...] | None = None,
    metrics: tuple[str, ...] | None = None,
) -> Panel:
    spec = CATALOG[number]
    dimensions = dimensions if dimensions is not None else spec.dimensions
    metrics = metrics if metrics is not None else spec.metrics
    columns = [COLUMNS.get(field, field.capitalize()) for field in (*dimensions, *metrics)]
    if number == 8:
        columns[0] = "Class"
    body = [
        [Cell(dimension_label(field, row[field], number)) for field in dimensions] for row in rows
    ]
    for metric in metrics:
        values = _measurements(metric, rows, reported, compare=number == 6)
        for row, cell in zip(body, values, strict=True):
            row.append(cell)
    return Panel(title, columns, body, len(dimensions))


def panels_for(number: int, rows: list[dict], reported: bool) -> list[Panel]:
    """Build one shared layout for Markdown and LaTeX."""
    spec = CATALOG[number]
    if number in MATRIX_TABLES:
        return _matrix(number, rows, reported)
    if number == 3:
        return [
            _flat(number, rows, reported, "Scene composition", spec.dimensions[:-1]),
            _flat(number, rows, reported, "Sampling", ("scenario", "randomization")),
        ]
    if number == 10:
        return [
            _flat(
                number, rows, reported, "Decoding and end-to-end latency", metrics=spec.metrics[:5]
            ),
            _flat(number, rows, reported, "Reliability by class", metrics=spec.metrics[5:]),
        ]
    if number in {8, 12, 13}:
        field, group = spec.dimensions
        panels = []
        for value in dict.fromkeys(row[group] for row in rows):
            group_rows = [row for row in rows if row[group] == value]
            title = dimension_label(group, value, number)
            metrics = spec.metrics
            if number == 8 and value != "conformal":
                metrics = metrics[:3]
            elif number == 12 and value != "cordon":
                metrics = metrics[:3]
            elif number == 13 and value == "semfilter_llm":
                metrics = metrics[:2]
            panels.append(_flat(number, group_rows, reported, title, (field,), metrics))
        return panels
    return [_flat(number, rows, reported)]
