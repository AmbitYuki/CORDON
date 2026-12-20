from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import NormalDist
from typing import Literal

from cordon.core import CLASSES

Fault = Literal["none", "shrink", "inject", "corrupt", "latency", "outage"]


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    dt: float = 0.05
    vmax: float = 2.0
    zlo: float = 0.35
    zhi: float = 4.0
    period: float = 2.0
    slots: int = 4
    trigger: float = 3.0
    hedge: bool = True
    reflex: bool = True
    deliberation: bool = True
    onboard: bool = True
    decay: float = 2.0
    fault: Fault = "none"
    fault_rate: float = 0.3
    episode_seconds: float = 120.0
    dispatch_mode: Literal["deadline", "fixed"] = "deadline"
    merge_mode: Literal["join", "lww"] = "join"
    application: float = 0.08
    guard: float = 0.30
    beta: float = 0.95
    hedge_delay: float = 0.059
    hedge_reference: float = 3.0
    hedge_ttl: float = 1.5
    hedge_gain: float = 0.5
    hedge_cap: float = 3.0
    speed_floor: float = 0.45
    drift_bound: float = 3.0
    decay_cutoff: float = 0.01
    release_grace: float = 0.35
    gate_range: float = 5.0
    jitter: bool = True
    reanchor: bool = True
    authority_decay: bool = True

    def __post_init__(self) -> None:
        if type(self.reanchor) is not bool or type(self.authority_decay) is not bool:
            raise ValueError("reanchor and authority_decay must be boolean")
        if type(self.slots) is not int or self.slots < 1:
            raise ValueError("slots must be a positive integer")
        if (
            not 0 < self.speed_floor <= self.vmax
            or not self.zlo < self.zhi
            or not all(map(isfinite, (self.zlo, self.zhi)))
        ):
            raise ValueError("invalid speed or altitude bounds")
        if not 0.5 <= self.beta < 1 or not 0 < self.decay_cutoff < 1:
            raise ValueError("invalid latency quantile or authority cutoff")
        if self.hedge_cap < 1 or not 0 <= self.fault_rate <= 1:
            raise ValueError("hedge_cap must be >= 1 and fault_rate in [0, 1]")
        if self.dispatch_mode not in ("deadline", "fixed") or self.merge_mode not in (
            "join",
            "lww",
        ):
            raise ValueError("unsupported runtime ablation")
        if self.fault not in ("none", "shrink", "inject", "corrupt", "latency", "outage"):
            raise ValueError(f"unsupported fault {self.fault!r}")
        for key in (
            "dt",
            "period",
            "trigger",
            "decay",
            "episode_seconds",
            "hedge_reference",
            "hedge_ttl",
            "gate_range",
            "drift_bound",
            "vmax",
            "hedge_cap",
        ):
            if not isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        for key in ("application", "guard", "hedge_gain", "hedge_delay", "release_grace"):
            if not isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class Profile:
    name: str
    prompt: int
    completion: int
    median: float
    p95: float
    rate: float
    reliability: tuple[float, ...]

    @property
    def sigma(self) -> float:
        return (self.p95 - self.median) / NormalDist().inv_cdf(0.95)

    def estimate(self, tokens_in: int, tokens_out: int) -> float:
        overhead = self.median - self.completion / self.rate
        return overhead * (0.5 + 0.5 * tokens_in / self.prompt) + tokens_out / self.rate

    def quality(self, kind: str) -> float:
        return self.reliability[CLASSES.index(kind)]


PROFILES = (
    Profile("deliberative", 1152, 96, 1.710, 2.380, 71, (0.97, 0.94, 0.88, 0.93, 0.91, 0.88)),
    Profile("remote", 214, 26, 0.332, 0.521, 118, (0.94, 0.90, 0.84, 0.82, 0.88, 0.84)),
    Profile("onboard", 214, 26, 0.411, 0.563, 86, (0.86, 0.79, 0.71, 0.64, 0.76, 0.71)),
)


@dataclass(frozen=True, slots=True)
class Choice:
    endpoint: str
    median: float
    sigma: float
    bound: float
    quality: float
    tokens_in: int
    tokens_out: int


def estimate(
    p: Profile, cfg: RuntimeConfig, queue: float, tokens: tuple[int, int] | None = None
) -> Choice:
    lin, lout = tokens or (p.prompt, p.completion)
    median = p.estimate(lin, lout)
    bound = median + queue + NormalDist().inv_cdf(cfg.beta) * p.sigma
    return Choice(p.name, median, p.sigma, bound, 0.0, lin, lout)


def dispatch(
    kind: str,
    available: float,
    connected: bool,
    queue: float | dict[str, float],
    cfg: RuntimeConfig,
    lengths: dict[str, tuple[int, int]] | None = None,
) -> Choice | None:
    """Choose an event endpoint using its completion quantile in simulated seconds."""
    if not cfg.reflex:
        return None
    options = []
    for p in PROFILES:
        if p.name == "onboard" and not cfg.onboard:
            continue
        if p.name != "onboard" and not connected:
            continue
        if p.name == "deliberative" and not cfg.deliberation:
            continue
        wait = queue[p.name] if isinstance(queue, dict) else queue
        eta = estimate(p, cfg, wait, (lengths or {}).get(p.name))
        if cfg.dispatch_mode == "fixed":
            if p.name != ("remote" if connected else "onboard"):
                continue
        elif eta.bound > available + 1e-10:
            continue
        options.append(
            Choice(
                p.name,
                eta.median,
                eta.sigma,
                eta.bound,
                p.quality(kind),
                eta.tokens_in,
                eta.tokens_out,
            )
        )
    return max(options, key=lambda item: (item.quality, -item.bound, item.endpoint), default=None)
