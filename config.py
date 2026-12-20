from __future__ import annotations

import json
import math
import tomllib
from dataclasses import asdict, dataclass, fields, field, replace
from importlib.resources import files
from pathlib import Path
from typing import Any

from .calibration import Calibrator, load_factors
from .cognition import RuntimeConfig
from .control import ControlConfig
from .core import CLASSES
from .geometry import GeometryConfig
from .language import SurrogateBackend, TransformersBackend
from .simulation import WorldConfig

RESOURCES = files("cordon.resources")
SCENARIOS = {
    "S1": "Static",
    "S2": "Traffic",
    "S3": "Intruder",
    "S4": "Gates",
    "S5": "Gust",
    "S6": "Mixed",
}
FAULTS = ("none", "shrink", "inject", "corrupt", "latency", "outage")
LANGUAGE_BASELINES = ("llm_waypoints", "semfilter_llm", "uavgent", "llm2swarm")
LEARNED = ("gcbf_plus", "macpo")
MAIN = ("mpc_cbf", *LEARNED, *LANGUAGE_BASELINES, "cordon")
ABLATIONS = (
    "cordon",
    "hedge_only",
    "no_dominance",
    "no_filter",
    "no_floor",
    "quantile",
    "mode",
    "no_grammar",
    "no_ladder",
    "no_salience",
    "no_hedge",
    "no_reflex",
    "no_deliberation",
    "fixed_dispatch",
    "lww",
    "no_reanchor",
    "no_decay",
    "no_onboard",
)
VARIANTS = (*MAIN, *ABLATIONS[1:], "floor")


@dataclass(frozen=True)
class Learning:
    checkpoint_dir: str = "runs/checkpoints"
    device: str = "cpu"

    def path(self, method: str):
        path = Path(self.checkpoint_dir) / (method + ".pt")
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Train with python -m cordon.learned or use python -m cordon.paper --stages main"
            )
        return path


@dataclass(frozen=True)
class Model:
    backend: str
    top_m: int
    epsilon: float
    mode: str
    factors: str
    models: dict[str, str] = field(default_factory=dict)

    dtype: str = "auto"
    device_map: str = "auto"
    quantize: tuple[str, ...] = ()
    grammar: bool = True
    salience: bool = True

    def build(self):
        options = dict(top_m=self.top_m, grammar=self.grammar, salience=self.salience)
        if self.backend == "surrogate":
            return SurrogateBackend(**options)
        if self.backend == "transformers":
            return TransformersBackend(
                models=self.models,
                device_map=self.device_map,
                dtype=self.dtype,
                quantize=self.quantize,
                **options,
            )
        raise ValueError(f"Unknown backend {self.backend}")

    def coefficients(self):
        if self.factors == "table8":
            return json.loads((RESOURCES / "table8.json").read_text("utf-8"))
        values = load_factors(Path(self.factors))
        if set(values) != set(CLASSES):
            raise ValueError("Factor file must contain all six entity classes")
        return values

    def calibrator(self):
        return Calibrator(self.coefficients(), epsilon=self.epsilon, mode=self.mode)


@dataclass(frozen=True)
class Experiment:
    seconds: float
    plan_stride: int
    check_stride: int
    trace_stride: int
    filter: bool
    ladder: bool


@dataclass(frozen=True)
class Config:
    simulation: WorldConfig
    control: ControlConfig
    geometry: GeometryConfig
    cognition: RuntimeConfig
    model: Model
    experiment: Experiment
    variant: str = "cordon"
    learning: Learning = Learning()

    def as_dict(self):
        return asdict(self)

    def validate(self):
        c, m, e, r = self.control, self.model, self.experiment, self.cognition
        for value in (
            e.seconds,
            c.step,
            c.dt,
            c.amax,
            c.vmax,
            self.simulation.radius,
            r.period,
            r.trigger,
            r.decay,
            c.filter_range,
            c.alpha1,
            c.alpha2,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    "Time intervals, gains, and physical limits must be finite and positive"
                )
        if not 0 <= c.zlo < c.zhi or e.seconds < c.dt:
            raise ValueError("Invalid flight envelope or duration")
        for value in (
            e.plan_stride,
            e.check_stride,
            e.trace_stride,
            c.horizon,
            c.iterations,
            r.slots,
            m.top_m,
            self.geometry.beads,
        ):
            if type(value) is not int or value < 1:
                raise ValueError("Counts and strides must be positive integers")
        if m.mode not in {"mode", "quantile", "conformal"} or not 0 < m.epsilon < 1:
            raise ValueError("Invalid magnitude decoding settings")
        if m.backend not in {"surrogate", "transformers"} or r.fault not in FAULTS:
            raise ValueError("Unknown backend or fault")
        if not 0 <= r.fault_rate <= 1 or not 0 < self.geometry.confidence < 1:
            raise ValueError("Invalid probability")
        if m.backend == "transformers":
            required = {"deliberative", "remote", "onboard"}
            if not required <= set(m.models) <= required | {"local"}:
                raise ValueError("Specify all three local model directories and optionally local")
            if set(m.quantize) - m.models.keys():
                raise ValueError("Quantized endpoints must be configured")
        if self.variant not in VARIANTS or not self.learning.checkpoint_dir:
            raise ValueError("Invalid method or checkpoint directory")
        return self

    def derive(
        self, *, variant: str = "cordon", seconds: float | None = None, fault: str | None = None
    ):
        if self.variant != "cordon" or variant not in VARIANTS:
            raise ValueError("Derive each variant from an unmodified base configuration")
        e, r, m = self.experiment, self.cognition, self.model
        if seconds is not None:
            e = replace(e, seconds=seconds)
        r = replace(r, episode_seconds=e.seconds, fault=fault if fault is not None else r.fault)
        g = self.geometry
        if variant in {"no_floor", "no_dominance"}:
            g = replace(g, dominance=False)
        if variant == "no_floor":
            e = replace(e, filter=False)
        if variant == "no_decay":
            r = replace(r, authority_decay=False)
        if variant == "no_reanchor":
            r = replace(r, reanchor=False)
        if variant in {"no_salience", "no_grammar"}:
            m = replace(m, **{variant[3:]: False})
        if variant in LEARNED:
            e = replace(e, ladder=False)
        if variant in {"mpc_cbf", "floor", "hedge_only", *LEARNED}:
            r = replace(r, hedge=variant == "hedge_only", deliberation=False, reflex=False)
        if variant in {"mode", "quantile"}:
            m = replace(m, mode=variant)
        if variant in {"no_filter", "no_ladder"}:
            e = replace(e, **{variant[3:]: False})
        if variant in {"no_hedge", "no_reflex", "no_deliberation", "no_onboard"}:
            r = replace(r, **{variant[3:]: False})
        if variant == "fixed_dispatch":
            r = replace(r, dispatch_mode="fixed")
        if variant == "lww":
            r = replace(r, merge_mode="lww")
        return replace(
            self, experiment=e, cognition=r, model=m, geometry=g, variant=variant
        ).validate()


def _section(cls, raw: dict[str, Any], **inherited):
    keys = {f.name for f in fields(cls) if f.init}
    extra = raw.keys() - keys
    conflict = raw.keys() & inherited.keys()
    if extra or conflict:
        raise ValueError(f"{cls.__name__} unknown or inherited keys: {sorted(extra | conflict)}")
    return cls(**raw, **inherited)


def load_config(path: str | Path | None = None) -> Config:
    data = tomllib.loads((RESOURCES / "default.toml").read_text("utf-8"))
    if path is not None:
        with open(path, "rb") as src:
            overrides = tomllib.load(src)
        for section, values in overrides.items():
            if section not in data or not isinstance(values, dict):
                raise ValueError(f"Unknown configuration section {section!r}")
            data[section].update(values)
    base = data["platform"]
    if set(base) != {"dt", "radius", "amax", "vmax", "zlo", "zhi"}:
        raise ValueError("Unexpected platform key")

    def inherit(*names):
        return {key: base[key] for key in names}

    exp = _section(Experiment, data["experiment"])
    ctl = _section(ControlConfig, data["control"], **inherit("dt", "amax", "vmax", "zlo", "zhi"))
    world = _section(WorldConfig, data["simulation"], **inherit("dt", "radius", "amax", "vmax"))
    geo = _section(
        GeometryConfig,
        data["geometry"],
        step=ctl.step,
        horizon=ctl.horizon,
        tube=world.gate_tube,
        grid_speed=ctl.vmax,
        **inherit("radius", "zlo", "zhi"),
    )
    runtime = _section(
        RuntimeConfig,
        data["cognition"],
        episode_seconds=exp.seconds,
        **inherit("dt", "vmax", "zlo", "zhi"),
    )
    if "quantize" in data["model"]:
        data["model"]["quantize"] = tuple(data["model"]["quantize"])
    return Config(
        world,
        ctl,
        geo,
        runtime,
        _section(Model, data["model"]),
        exp,
        learning=_section(Learning, data["learning"]),
    ).validate()
