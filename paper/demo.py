from __future__ import annotations

from pathlib import Path

from ..config import load_config
from ..experiments.episode import Episode, simulate
from ..experiments.replay import verify
from ..language.models import probe
from ..reporting.playback import export_reports
from ..storage import write_json
from .design import config_file
from .pipeline import _start_backend, guard


def run_demo(folder: Path, config: Path | None, download: bool):
    cfg = load_config(config or config_file("qwen_cpu.toml"))
    if cfg.model.backend != "transformers":
        raise ValueError("A live demo needs local weights")
    if (folder / "run.json").exists() or (folder / "provenance.json").exists():
        raise ValueError("Run this demo in its own folder")
    guard(folder / "demo.json", cfg.as_dict())
    backend = _start_backend(cfg, folder, download, 1)
    result = probe(backend, tuple(cfg.model.models))
    write_json(folder / "probe.json", result)
    episode = simulate(cfg.derive(seconds=2.0), "S3", 7, 1, backend=backend)
    target = folder / "flight"
    episode.save(target)
    replay = verify(Episode.load(target))
    write_json(target / "verification.json", replay)
    export_reports(episode, target)
    if not episode.summary["generated_replies"]:
        raise RuntimeError("No model output reached the simulator. Check the service profile.")
    return {
        "probe": folder / "probe.json",
        "replay": target / "replay.html",
        "verification": replay,
        "backend": cfg.model.backend,
        "generated_replies": episode.summary["generated_replies"],
        "accepted": sum(event["accepted"] for event in episode.events if event["type"] == "reply"),
    }
