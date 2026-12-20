from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from cordon.calibration import fit, load_factors, load_records, sensitivity, evaluate
from cordon.experiments.episode import Episode
from cordon.experiments.replay import verify
from cordon.experiments.statistics import summarize
from cordon.experiments.study import Study
from cordon.storage import dump_json, read_json, write_rows


ROOT = Path(__file__).resolve().parents[1]


def _compare(result, reference, where):
    if dump_json(result) != dump_json(reference):
        raise ValueError(f"Saved data and computed result differ: {where}")


def inspect(folder: Path):
    report = {"flights": {}, "calibrations": {}, "studies": {}}
    for name in ("full", "refit", "gust_check/quick", "gust_check/default"):
        path = folder / name
        verification = verify(Episode.load(path))
        if not verification["verified"]:
            raise ValueError(f"Replay failed for {path}")
        report["flights"][name] = verification
    for name in ("calibration", "enumerated"):
        path = folder / name
        calibration = load_records(path / "calibration.json")
        heldout = load_records(path / "heldout.json")
        metadata = read_json(path / "report.json")
        factors = fit(calibration, metadata["alpha"], metadata["epsilon"])
        _compare(factors, load_factors(path / "factors.json"), path)
        coverage = evaluate(heldout, factors, metadata["epsilon"])
        _compare([r for r in coverage if r["kind"] == "overall"], metadata["overall"], path)
        with TemporaryDirectory() as work:
            for file, rows in [
                ("coverage.csv", coverage),
                ("sensitivity.csv", sensitivity(calibration, heldout)),
            ]:
                check = Path(work) / file
                write_rows(check, rows)
                if check.read_text(encoding="utf-8") != (path / file).read_text(encoding="utf-8"):
                    raise ValueError(f"Unexpected data in {path / file}")
        report["calibrations"][name] = len(heldout)
    for name in ("pilot", "runtime", "disruptions", "scale_check"):
        path = folder / name
        design = Study.load(ROOT / f"configs/studies/{name}.toml")
        manifest = read_json(path / "manifest.json")
        payload = {key: value for key, value in manifest.items() if key != "digest"}
        _compare(
            manifest["digest"],
            hashlib.sha256(dump_json(payload).encode()).hexdigest(),
            path / "manifest.json",
        )
        _compare(manifest["study"], {key: getattr(design, key) for key in manifest["study"]}, path)
        rows = []
        for trial in design.trials():
            check = read_json(path / "trials" / f"{trial.key}.json")
            if check["key"] != trial.key or check["digest"] != manifest["digest"]:
                raise ValueError(f"Checkpoint mismatch for {trial.key}")
            rows.append(check["row"])
        reference = read_json(path / "summary.json")
        projected = [
            {k: row[k] for k in original}
            for row, original in zip(summarize(rows), reference, strict=True)
        ]
        _compare(projected, reference, path / "summary.json")
        report["studies"][name] = len(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "examples/results")
    print(dump_json(inspect(parser.parse_args().folder), pretty=True))
