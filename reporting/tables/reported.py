from __future__ import annotations

import csv
from importlib.resources import files

from .catalog import CATALOG


def reported_tables() -> dict[int, list[dict]]:
    """Return a fresh copy of the published aggregates, never simulation defaults."""
    result = {}
    for number, spec in CATALOG.items():
        resource = files(__package__).joinpath("data", f"table{number:02d}.csv")
        with resource.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != spec.columns:
                raise ValueError(f"Unexpected column layout in paper table {number}")
            rows = []
            for record in reader:
                row = {}
                for name, value in record.items():
                    if value == "":
                        row[name] = None
                    elif name == "n":
                        row[name] = int(value)
                    elif name in ("alpha", "epsilon") or name not in spec.dimensions:
                        row[name] = float(value)
                    else:
                        row[name] = value
                rows.append(row)
        result[number] = spec.normalize(rows)
    return result
