from __future__ import annotations

import argparse
from pathlib import Path

from cordon.calibration import load_records
from cordon.storage import write_rows, write_json


def audit(binary: Path, exhaustive: Path, out: Path):
    deviations = []
    checked = 0
    for name in ("calibration", "heldout"):
        records = load_records(binary / f"{name}.json")
        reference = {r.key: r for r in load_records(exhaustive / f"{name}.json")}
        if set(reference) != {r.key for r in records}:
            raise ValueError("Different calibration or evaluation splits")
        for row in records:
            other = reference[row.key]
            if (
                other.monotone is None
                or other.proposal != row.proposal
                or row.rollouts != other.rollouts
            ):
                raise ValueError(
                    f"Missing exhaustive reference or inconsistent proposal for {row.key}"
                )
            tested = dict(other.trials)
            if any(abs(tested[mag] - clearance) > 1e-8 for mag, clearance in row.trials):
                raise ValueError(f"Noise or rollout mismatch for {row.key}")
            checked += 1
            if row.oracle != other.oracle or not other.monotone:
                deviations.append(
                    {
                        "split": name,
                        "kind": row.kind,
                        "seed": row.seed,
                        "index": row.index,
                        "binary": row.oracle,
                        "exhaustive": other.oracle,
                        "monotone": other.monotone,
                        "mismatch": row.oracle != other.oracle,
                    }
                )
    write_rows(out / "deviations.csv", deviations)
    write_json(
        out / "checks.json",
        {
            "checked": checked,
            "nonmonotone": sum(not r["monotone"] for r in deviations),
            "different_minimum": sum(r["mismatch"] for r in deviations),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("binary", "exhaustive", "out"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
