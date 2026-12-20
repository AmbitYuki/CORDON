from __future__ import annotations

from dataclasses import replace
from math import ceil
from random import Random

from cordon.core import Proposal, Reply

from .profiles import RuntimeConfig


def outage_windows(
    duration: float, fraction: float, rng: Random
) -> tuple[tuple[float, float], ...]:
    budget = fraction * duration
    if budget <= 0:
        return ()
    n = max(1, ceil(budget / 10.0))
    bursts = [budget / n] * n
    for i in range(1, n):
        delta = rng.uniform(-1.0, 1.0) * max(
            0.0, min(10.0 - bursts[i], bursts[i] - 5.0, 10.0 - bursts[i - 1], bursts[i - 1] - 5.0)
        )
        bursts[i] += delta
        bursts[i - 1] -= delta
    gaps = [rng.uniform(0.05, 1.0) for _ in range(n + 1)]
    scale = (duration - budget) / sum(gaps)
    windows = []
    now = 0.0
    for length, gap in zip(bursts, gaps):
        now += gap * scale
        windows.append((now, now + length))
        now += length
    return tuple(windows)


class Links:
    def __init__(self, cfg: RuntimeConfig, seed: int):
        self.cfg, self.seed = cfg, seed
        self._schedule: dict[str, tuple[tuple[float, float], ...]] = {}
        self._override: dict[str, bool] = {}

    def set_link(self, uid: str, connected: bool | None) -> None:
        if connected is None:
            self._override.pop(uid, None)
        else:
            self._override[uid] = connected

    def connected(self, uid: str, time: float) -> bool:
        if uid in self._override:
            return self._override[uid]
        if self.cfg.fault != "outage":
            return True
        if uid not in self._schedule:
            self._schedule[uid] = outage_windows(
                self.cfg.episode_seconds, self.cfg.fault_rate, Random(f"link/{self.seed}/{uid}")
            )
        return not any(lo <= time < hi for lo, hi in self._schedule[uid])


def perturb(reply: Reply, fault: str) -> Reply:
    if fault == "shrink":
        records = tuple(
            Proposal(replace(p.token, mag=1.0, shape="iso", frame="body"), (1.0,) + (0.0,) * 20)
            for p in reply.proposals
        )
        return Reply(proposals=records)
    if fault == "corrupt":
        records = tuple(
            replace(p, token=replace(p.token, id="__unknown__")) for p in reply.proposals[1::2]
        )
        return Reply(proposals=records)
    return reply
