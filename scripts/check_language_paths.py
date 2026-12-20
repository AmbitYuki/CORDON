from __future__ import annotations

import argparse
from pathlib import Path

from cordon.config import LANGUAGE_BASELINES, load_config
from cordon.experiments.episode import simulate
from cordon.experiments.replay import verify
from cordon.storage import write_json, write_rows


def run(config: Path, out: Path, seconds: float, seed: int):
    cfg = load_config(config)
    if cfg.model.backend != "transformers":
        raise ValueError("Choose a Transformers profile")
    backend = cfg.model.build()
    write_json(out / "checkpoints.json", backend.preflight())
    rows = []
    for name in (*LANGUAGE_BASELINES, "cordon", "no_grammar"):
        episode = simulate(
            cfg.derive(variant=name, seconds=seconds), "S3", seed, n=1, backend=backend
        )
        replay = verify(episode)
        replies = [r for r in episode.events if r["type"] == "reply"]
        write_json(
            out / f"{name}.json",
            {
                "summary": episode.summary,
                "verify": replay,
                "replies": replies,
                "last_audit": backend.last_audit.as_dict() if replies else None,
            },
        )
        row = dict(
            variant=name,
            scenario="S3",
            seed=seed,
            seconds=seconds,
            completed=len(replies),
            accepted=sum(r["accepted"] for r in replies),
            invalid=episode.summary["invalid_replies"],
            max_position_error=replay["max_position_error"],
        )
        rows.append(row)
        write_rows(out / "summary.csv", rows)
        print(row, flush=True)
    if not all(r["completed"] for r in rows):
        raise RuntimeError("Some control paths received no reply. Increase --seconds.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Verify real-generation and replay paths on a short S3 mission"
    )
    cli.add_argument("--config", type=Path, default=Path("configs/qwen_cpu.toml"))
    cli.add_argument("--out", type=Path, default=Path("runs/language_paths"))
    cli.add_argument("--seconds", type=float, default=3.3)
    cli.add_argument("--seed", type=int, default=7)
    run(**vars(cli.parse_args()))
