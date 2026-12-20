from __future__ import annotations

import sysconfig
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ..config import Config, load_config
from ..experiments.study import Study

STUDIES = ("main", "ablation", "faults", "events", "scale")
STAGES = ("train", "calibration", *STUDIES, "sensitivity", "backbones")
LEVELS = (0.2, 0.1, 0.05, 0.02)
TAILS = (0.3, 0.2, 0.1, 0.05)
MODELS = {
    "qwen_7b": "Qwen2.5-7B / 1.5B",
    "qwen_14b": "Qwen2.5-14B / 3B",
    "qwen": "Qwen2.5-32B / 7B",
    "llama_8b": "Llama-3.1-8B / 8B",
    "llama_70b": "Llama-3.1-70B / 8B",
}


def config_file(relative: str):
    candidates = (
        Path(__file__).resolve().parents[2] / "configs",
        Path(sysconfig.get_path("data")) / "share/cordon-repro/configs",
        Path.cwd() / "configs",
    )
    for directory in candidates:
        if (directory / relative).is_file():
            return directory / relative
    raise FileNotFoundError(f"Missing bundled protocol file {relative}")


@dataclass(frozen=True)
class Profile:
    name: str
    config: str
    splits: int
    per_class: int
    rollouts: int
    gcbf_steps: int
    macpo_steps: int
    search: bool = False

    def study(self, stage: str):
        family = "ablation" if stage == "sensitivity" else stage
        original = Study.load(config_file(f"studies/{family}.toml"))
        if stage == "sensitivity":
            original = replace(original, variants=("cordon",))
        if self.name == "paper":
            return original
        if self.name == "case":
            return replace(
                original,
                seeds=(7,),
                episodes=1,
                bootstrap=0,
                sizes=original.sizes if stage == "scale" else (2,),
                seconds=120.0,
            )
        if self.name == "pilot":
            return replace(original, seeds=(7, 19), episodes=1, bootstrap=500)
        return replace(
            original,
            seeds=(7,),
            episodes=1,
            bootstrap=0,
            sizes=original.sizes if stage == "scale" else (2,),
            seconds={"scale": 1.0, "events": 5.0}.get(stage, 3.0),
        )


PROFILES = {
    "smoke": Profile("smoke", "quick.toml", 1, 50, 2, 96, 96),
    "case": Profile("case", "quick.toml", 1, 100, 5, 2048, 2048),
    "pilot": Profile("pilot", "quick.toml", 2, 100, 5, 2048, 2048),
    "paper": Profile("paper", "qwen.toml", 5, 200, 10, 2_000_000, 10_000_000, True),
}


def base_config(profile: Profile, path: Path | None, out: Path, device: str):
    cfg = load_config(path or config_file(profile.config))
    if profile.name == "paper" and cfg.model.backend != "transformers":
        raise ValueError(
            "The paper profile requires real local weights. Use pilot for surrogate studies."
        )
    if profile.name in {"case", "smoke"}:
        cfg = replace(cfg, experiment=replace(cfg.experiment, plan_stride=5, check_stride=20))
    return replace(
        cfg, learning=replace(cfg.learning, checkpoint_dir=str(out / "checkpoints"), device=device)
    ).validate()


def grid_id(alpha: float, epsilon: float):
    return f"a{round(100 * alpha):02d}_e{round(100 * epsilon):02d}"


def select(profile: Profile, requested: list[str], backbones: list[str] | None, cfg: Config):
    all_stages = requested == ["all"]
    if "all" in requested and not all_stages:
        raise ValueError("Select all or a list of individual stages")
    wanted = set(STAGES if all_stages else requested)
    if all_stages and profile.name == "case":
        wanted = {"main", "ablation"}
        if backbones:
            wanted.add("backbones")
    if all_stages and profile.name != "paper" and not backbones:
        wanted.discard("backbones")
    if "main" in wanted:
        wanted.add("train")
    if wanted.intersection((*STUDIES, "sensitivity")):
        wanted.add("calibration")
    if backbones and "backbones" not in wanted:
        raise ValueError("--backbones requires --stages backbones or all")
    selected = tuple(backbones or ("qwen_7b", "qwen_14b", "qwen")) if "backbones" in wanted else ()
    if len(selected) != len(set(selected)):
        raise ValueError("Backbone names must be distinct")
    stages = tuple(k for k in STAGES if k in wanted)
    runs = {}
    for name in stages:
        if name == "train" or name == "calibration":
            continue
        design = profile.study(name)
        multiplicity = {"sensitivity": len(LEVELS) * len(TAILS), "backbones": len(selected)}.get(
            name, 1
        )
        runs[name] = {
            "design": asdict(design),
            "instances": multiplicity,
            "episodes": multiplicity * sum(1 for _ in design.trials()),
        }
    return {
        "profile": asdict(profile),
        "backend": cfg.model.backend,
        "models": cfg.model.models if cfg.model.backend == "transformers" else {},
        "stages": stages,
        "backbones": selected,
        "runs": runs,
        "total_episodes": sum(run["episodes"] for run in runs.values()),
        "training_steps": {"gcbf_plus": profile.gcbf_steps, "macpo": profile.macpo_steps}
        if "train" in stages
        else {},
        "calibration_scenes_per_model": 12 * profile.splits * profile.per_class
        if wanted & {"calibration", "backbones"}
        else 0,
    }
