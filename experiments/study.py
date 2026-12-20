from __future__ import annotations

import hashlib
import itertools
import multiprocessing
from functools import lru_cache
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..config import Config, SCENARIOS, VARIANTS, FAULTS, LEARNED
from ..storage import dump_json, read_json, write_json, write_rows
from .episode import simulate
from .statistics import compare, summarize


@dataclass(frozen=True)
class Study:
    scenarios: tuple[str, ...] = ("S6",)
    variants: tuple[str, ...] = ("cordon",)
    seeds: tuple[int, ...] = (7,)
    faults: tuple[str, ...] = ("none",)
    sizes: tuple[int, ...] = (0,)
    episodes: int = 1
    seconds: float | None = None
    bootstrap: int = 10000
    timing: bool = False
    events: bool = False

    @classmethod
    def load(cls, path: Path):
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        if set(data) != {"study"}:
            raise ValueError("Expected a single [study] section")
        config = cls(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in data["study"].items()}
        )
        for vector in (
            config.scenarios,
            config.variants,
            config.seeds,
            config.faults,
            config.sizes,
        ):
            if not isinstance(vector, tuple) or not vector or len(set(vector)) != len(vector):
                raise ValueError("Study axes must be nonempty arrays of distinct values")
        if (
            set(config.scenarios) - SCENARIOS.keys()
            or set(config.variants) - set(VARIANTS)
            or set(config.faults) - set(FAULTS)
        ):
            raise ValueError("Invalid scenario, variant, or fault")
        if (
            any(
                type(x) is not int or x < 0
                for x in (*config.seeds, *config.sizes, config.bootstrap, config.episodes)
            )
            or config.episodes < 1
        ):
            raise ValueError("Invalid seed, size, bootstrap or episode count")
        if 0 in config.sizes and len(config.sizes) > 1:
            raise ValueError("Use [0] for default sizes or specify only explicit sizes")
        if not all(isinstance(flag, bool) for flag in (config.timing, config.events)):
            raise ValueError("Expected boolean timing and events flags")
        return config

    def trials(self):
        seeds = {}
        for root, idx in itertools.product(self.seeds, range(self.episodes)):
            actual = (
                root
                if self.episodes == 1
                else int(np.random.SeedSequence([root, idx]).generate_state(1)[0])
            )
            if actual in seeds:
                raise ValueError("Generated duplicate episode seeds")
            seeds[actual] = root
        for scenario, variant, fault, size, seed in itertools.product(
            self.scenarios, self.variants, self.faults, self.sizes, seeds
        ):
            yield Trial(scenario, variant, fault, size, seed, seeds[seed], self.seconds)


@dataclass(frozen=True)
class Trial:
    scenario: str
    variant: str
    fault: str
    size: int
    seed: int
    seed_group: int
    seconds: float | None

    @property
    def key(self):
        return f"{self.scenario}-{self.variant}-{self.fault}-n{self.size}-{self.seed}"


@lru_cache(maxsize=2)
def _restore(variant: str, path: Path, device: str, modified: int):
    from ..learned import load_policy

    return load_policy(variant, path, device)


def _run(trial: Trial, config: Config, study: Study, backend=None):
    run_cfg = config.derive(variant=trial.variant, seconds=trial.seconds, fault=trial.fault)
    policy = None
    if trial.variant in LEARNED:
        path = config.learning.path(trial.variant).resolve()
        policy = _restore(trial.variant, path, config.learning.device, path.stat().st_mtime_ns)
    episode = simulate(
        run_cfg,
        trial.scenario,
        trial.seed,
        trial.size or None,
        capture=False,
        backend=backend,
        learned_policy=policy,
        collect_events=study.events,
        measure=study.timing,
    )
    result = {**episode.summary, "seed_group": trial.seed_group}
    if study.events:
        from ..reporting.events import event_rows

        result["_events"] = event_rows(episode)
    return result


@lru_cache(maxsize=256)
def _checksum(path: Path, size: int, modified: int):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checksum(path: Path):
    info = path.stat()
    return _checksum(path.resolve(), info.st_size, info.st_mtime_ns)


def identity(config: Config, variants: tuple[str, ...]):
    artifacts = {}
    for method in sorted(set(variants) & set(LEARNED)):
        artifacts[method] = checksum(config.learning.path(method))
    if config.model.backend == "transformers":
        for folder in sorted(set(config.model.models.values())):
            root = Path(folder).expanduser()
            artifacts[folder] = {
                p.name: checksum(p)
                for p in sorted(root.iterdir())
                if p.is_file() and p.suffix in {".json", ".safetensors", ".txt", ".model", ".jinja"}
            }
    return artifacts


def fingerprint(config: Config, study: Study):
    root = Path(__file__).parents[1]
    sha = hashlib.sha256()
    for src in sorted(root.rglob("*.py")):
        if (
            src.relative_to(root).parts[0] in {"reporting", "paper", "cli.py", "__main__.py"}
            and src.name != "events.py"
        ):
            continue
        sha.update(src.relative_to(root).as_posix().encode())
        sha.update(src.read_bytes())
    data = {
        "artifacts": identity(config, study.variants),
        "study": asdict(study),
        "config": config.as_dict(),
        "coefficients": config.model.coefficients(),
        "source_sha256": sha.hexdigest(),
    }
    return {"digest": hashlib.sha256(dump_json(data).encode()).hexdigest(), **data}


def run_study(config: Config, study: Study, out: Path, workers: int = 1, *, backend=None):
    if workers < 1 or (config.model.backend == "transformers" and workers > 1):
        raise ValueError("Provide at least one worker and use one worker for local weights")
    if config.model.backend == "transformers" and backend is None:
        backend = config.model.build()
        backend.preflight()
    manifest = fingerprint(config, study)
    path = out / "manifest.json"
    if path.exists() and read_json(path)["digest"] != manifest["digest"]:
        raise ValueError("Study or source changed. Choose a fresh output directory")
    write_json(path, manifest)
    checkpoints = out / "trials"
    trials = list(study.trials())
    rows = {}
    pending = []
    for trial in trials:
        cached = checkpoints / f"{trial.key}.json"
        if cached.is_file():
            record = read_json(cached)
            if record.get("digest") != manifest["digest"] or record.get("key") != trial.key:
                raise ValueError(f"Incompatible checkpoint {cached}")
            rows[trial.key] = record["row"]
        else:
            pending.append(trial)

    def commit(trial: Trial, row: dict):
        record = {"digest": manifest["digest"], "key": trial.key, "row": row}
        write_json(checkpoints / f"{trial.key}.json", record)
        rows[trial.key] = row
        print(
            f"[{len(rows)}/{len(trials)}] {trial.key}  {row['outcome']}",
            file=sys.stderr,
            flush=True,
        )

    if workers == 1:
        if backend is None and pending:
            backend = config.model.build()
        for trial in pending:
            commit(trial, _run(trial, config, study, backend))
    elif pending:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            jobs = {executor.submit(_run, t, config, study): t for t in pending}
            for job in as_completed(jobs):
                commit(jobs[job], job.result())
    primary = ("scenario", "seed", "seed_group", "n", "variant", "fault", "backend", "outcome")
    results = []
    for trial in trials:
        row = rows[trial.key]
        ordered = (*primary, *sorted(row.keys() - set(primary)))
        results.append({key: row[key] for key in ordered})
    if study.events:
        details = []
        for row in results:
            group = {k: row[k] for k in ("scenario", "seed_group", "seed", "variant", "fault", "n")}
            for event in row.pop("_events"):
                details.append({**group, **dict(sorted(event.items()))})
        write_rows(out / "event_details.csv", details)
    table = summarize(results)
    write_rows(out / "episodes.csv", results)
    write_rows(out / "summary.csv", table)
    write_json(out / "summary.json", table)
    write_rows(out / "comparisons.csv", compare(results, study.bootstrap))
    return table
