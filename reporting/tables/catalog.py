from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True)
class TableSpec:
    title: str
    dimensions: tuple[str, ...]
    metrics: tuple[str, ...] = ()

    @property
    def columns(self) -> tuple[str, ...]:
        return self.dimensions + tuple(
            field for metric in self.metrics for field in (metric, metric + "_sd")
        )

    def normalize(self, rows: list[dict]) -> list[dict]:
        """Validate keys and retain missing measurements as empty cells."""
        result = []
        seen = set()
        for row in rows:
            key = tuple(row.get(k) for k in self.dimensions)
            if key in seen:
                raise ValueError(f"Duplicate row in {self.title}: {key!r}")
            seen.add(key)
            required = key if self.metrics else key[:1]
            if any(v is None or v == "" for v in required):
                raise ValueError(f"Incomplete dimensions in {self.title}: {key!r}")
            for axis in ("alpha", "epsilon"):
                if axis in self.dimensions:
                    value = row[axis]
                    if not isinstance(value, Real) or not 0 < value < 1:
                        raise ValueError(f"Expected {axis} in (0, 1) in {self.title}: {key!r}")
            for field in self.metrics:
                value = row.get(field)
                sd = row.get(field + "_sd")
                if value is None and sd is not None:
                    raise ValueError(f"SD without a mean in {self.title}: {key!r}, {field}")
                if any(
                    v is not None and (not isinstance(v, Real) or not math.isfinite(v))
                    for v in (value, sd)
                ):
                    raise ValueError(f"Non-finite or non-numeric {field} in {self.title}: {key!r}")
                if sd is not None and sd < 0:
                    raise ValueError(f"Negative SD in {self.title}: {key!r}, {field}")
            result.append({column: row.get(column) for column in self.columns})
        return result


CATALOG = {
    1: TableSpec("Controller parameters and notation", ("symbol", "meaning", "default")),
    2: TableSpec("Combining directives", ("component", "domain", "join", "effect")),
    3: TableSpec(
        "Scenario design",
        (
            "scenario",
            "name",
            "n",
            "buildings",
            "ground",
            "intruders",
            "gates",
            "gusts",
            "randomization",
        ),
    ),
    4: TableSpec(
        "Success and collisions by scenario", ("variant", "scenario"), ("sr_pct", "cr_pct")
    ),
    5: TableSpec(
        "Clearance and completion time by scenario", ("variant", "scenario"), ("dmin_m", "goal_s")
    ),
    6: TableSpec(
        "Component ablations",
        ("variant",),
        ("sr_pct", "cr_pct", "dmin_m", "goal_s", "pi_pct", "dmr_pct", "fv"),
    ),
    7: TableSpec(
        "Response to events", ("variant", "kind"), ("protection_ms", "model_ms", "dmin_m")
    ),
    8: TableSpec(
        "Buffer calibration by entity class",
        ("kind", "mode"),
        ("coverage_pct", "mean_magnitude", "mean_ratio", "q_hat"),
    ),
    9: TableSpec("Fault sensitivity", ("variant", "fault"), ("cr_pct", "sr_pct")),
    10: TableSpec(
        "Endpoint performance and validation",
        ("endpoint", "model"),
        (
            "prompt_tokens",
            "output_tokens",
            "median_ms",
            "p95_ms",
            "tokens_s",
            "building",
            "ground",
            "intruder",
            "gate",
            "gust",
        ),
    ),
    11: TableSpec(
        "Deadlines and dispatch shares",
        ("kind",),
        ("deadline_ms", "remote_pct", "onboard_pct", "deliberative_pct", "hedge_pct"),
    ),
    12: TableSpec(
        "Effect of fleet size",
        ("n", "variant"),
        ("sr_pct", "cr_pct", "calls", "plan_ms", "filter_ms"),
    ),
    13: TableSpec(
        "Model configurations",
        ("backbone", "variant"),
        ("sr_pct", "cr_pct", "coverage_pct", "dmr_pct", "invalid_pct"),
    ),
    14: TableSpec(
        "Risk and miscoverage sweep",
        ("alpha", "epsilon"),
        ("coverage_pct", "sr_pct", "pi_pct"),
    ),
}
PAPER_ONLY = frozenset({1, 2, 3, 10})
