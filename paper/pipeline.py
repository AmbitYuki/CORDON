from __future__ import annotations

import argparse
import gc
import hashlib
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

from ..calibration import fit, load_records, save_factors
from ..config import Config, load_config
from ..experiments.study import Study, fingerprint, identity, run_study
from ..storage import dump_json, read_json, write_json, serialize
from . import splits
from .design import LEVELS, MODELS, STUDIES, TAILS, Profile, config_file, grid_id


def note(message: str):
    print(message, file=sys.stderr, flush=True)


def guard(path: Path, payload: dict):
    expected = hashlib.sha256(dump_json(payload).encode()).hexdigest()
    if path.exists():
        record = read_json(path)
        if record != {"digest": expected, "inputs": serialize(payload)}:
            raise ValueError(f"Incompatible inputs in {path}. Choose a fresh --out")
        return
    write_json(path, {"digest": expected, "inputs": payload})


def _start_backend(config: Config, folder: Path, download: bool, workers: int):
    if config.model.backend == "transformers":
        if workers != 1:
            raise ValueError("Use --workers 1 for local models")
        if download:
            from ..language.weights import download_models

            note("Resolving local model revisions")
            download_models(config.model.models)
    backend = config.model.build()
    if config.model.backend == "transformers":
        note("Checking tokenizer templates, shard indices and tensors")
        write_json(folder / "weights.json", backend.preflight())
    return backend


def _train(config: Config, profile: Profile):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install the learned extra for main experiments") from exc
    from ..learned import train
    from ..learned.search import train_with_search

    torch.set_num_threads(1)
    directory = Path(config.learning.checkpoint_dir)
    budget = (profile.gcbf_steps, profile.macpo_steps)
    guard(
        directory / "protocol.json",
        {
            "steps": budget,
            "seed": 131071,
            "search": profile.search,
            "simulation": asdict(config.simulation),
            "device": config.learning.device,
            "source": fingerprint(replace(config, model=load_config().model), Study())[
                "source_sha256"
            ],
        },
    )
    for method, steps in zip(("gcbf_plus", "macpo"), budget, strict=True):
        note(f"Training or restoring {method} · {steps:,} environment steps")
        options = dict(resume=True, simulation=config.simulation)
        if profile.name == "smoke":
            options.update(episode_steps=16, rollout_steps=16)
        runner = train_with_search if profile.search else train
        runner(method, steps, 131071, directory, config.learning.device, **options)


def _calibrate(config: Config, profile: Profile, root: Path, backend):
    directory = root / "splits"
    args = argparse.Namespace(
        resolved=config,
        config=None,
        count=profile.per_class,
        seed=30001,
        rollouts=profile.rollouts,
        exhaustive=False,
        alpha=0.1,
        workers=1,
        resume=True,
        compact=False,
        out=directory,
        splits=profile.splits,
    )
    guard(
        directory / "protocol.json",
        {
            "profile": asdict(profile),
            "seed": args.seed,
            "alpha": args.alpha,
            "model": asdict(config.model),
            "geometry": asdict(config.geometry),
            "artifacts": identity(config, ()),
            "source": fingerprint(config, Study())["source_sha256"],
        },
    )
    note(f"Calibration · {profile.splits} splits · {profile.per_class} scenes/class/partition")
    splits.run(args, backend=backend)
    return replace(
        config, model=replace(config.model, factors=str(directory / "split_01/factors.json"))
    )


def _sensitivity(cfg: Config, profile: Profile, root: Path, backend, workers: int):
    data = load_records(root / "splits/split_01/calibration.json")
    design = profile.study("sensitivity")
    for alpha in LEVELS:
        for epsilon in TAILS:
            cell = grid_id(alpha, epsilon)
            folder = root / "sensitivity" / cell
            values = fit(data, alpha, epsilon)
            save_factors(folder / "factors.json", values)
            config = replace(
                cfg, model=replace(cfg.model, epsilon=epsilon, factors=str(folder / "factors.json"))
            )
            note(f"Compiler grid · {cell}")
            run_study(config, design, folder, workers, backend=backend)


def _backbone(name: str, profile: Profile, root: Path, download: bool, shared=None):
    out = root / "backbones" / name
    cfg = load_config(config_file(name + ".toml"))
    note(f"Backbone · {MODELS[name]}")
    if shared:
        cfg, backend = shared
        (out / "splits").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "splits/table8.csv", out / "splits/table8.csv")
        write_json(out / "splits/origin.json", {"source": "../../../splits/table8.csv"})
    else:
        if profile.name in {"case", "smoke"}:
            cfg = replace(cfg, experiment=replace(cfg.experiment, plan_stride=5, check_stride=20))
        backend = _start_backend(cfg, out, download, 1)
        cfg = _calibrate(cfg, profile, out, backend)
    run_study(cfg, profile.study("backbones"), out / "study", backend=backend)
    write_json(out / "model.json", {"label": MODELS[name], "roles": cfg.model.models})
    if not shared:
        write_json(out / "inference.json", backend.metrics())


def _collect():
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def execute(profile: Profile, cfg: Config, plan: dict, root: Path, workers: int, download: bool):
    stages = plan["stages"]
    pending = list(plan["backbones"])
    if workers < 1 or (workers > 1 and (pending or cfg.model.backend == "transformers")):
        raise ValueError("Select a positive worker count and a single worker for real weights")
    if download and cfg.model.backend != "transformers" and not pending:
        raise ValueError("--download requires a real model configuration")
    if (root / "demo.json").exists():
        raise ValueError("Choose a separate folder for experiments and model demos")
    if (root / "provenance.json").is_file() and read_json(root / "provenance.json")[
        "source"
    ] == "reported":
        raise ValueError("Choose a different folder for simulations and reported values")
    guard(root / "run.json", {"profile": asdict(profile), "config": cfg.as_dict()})
    write_json(root / "last_plan.json", plan)
    backend = None
    if "calibration" in stages:
        backend = _start_backend(cfg, root, download, workers)
    if "train" in stages:
        _train(cfg, profile)
    if "calibration" in stages:
        cfg = _calibrate(cfg, profile, root, backend)
    for name in STUDIES:
        if name in stages:
            note(f"Study · {name}")
            run_study(cfg, profile.study(name), root / name, workers, backend=backend)
    if "sensitivity" in stages:
        _sensitivity(cfg, profile, root, backend, workers)
    if backend is not None and cfg.model.backend == "transformers":
        for name in pending.copy():
            if (
                replace(cfg.model, factors="table8")
                == load_config(config_file(name + ".toml")).model
            ):
                _backbone(name, profile, root, download, shared=(cfg, backend))
                pending.remove(name)
        write_json(root / "last_inference.json", backend.metrics())
    del backend
    _collect()
    for name in pending:
        _backbone(name, profile, root, download)
        _collect()
