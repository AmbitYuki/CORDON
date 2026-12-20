from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, inf
from types import MappingProxyType

import numpy as np

from cordon.core import CLASSES, LATTICE, Proposal, Token
from cordon.language import quantile
from .records import Record, encode_number, unique_records, validate_factors

MODES = ("mode", "quantile", "conformal")


def _validate_level(level: float, name: str) -> None:
    if not 0 < level < 1:
        raise ValueError(f"{name} must be strictly between zero and one")


def order_statistic(scores: Iterable[float], alpha: float = 0.1) -> float:
    """Equation 14, with an explicit +inf atom at rank n+1."""
    _validate_level(alpha, "alpha")
    values = sorted(scores)
    if any(not x > 0 for x in values):
        raise ValueError("scores must be positive")
    rank = ceil((len(values) + 1) * (1 - Fraction(str(alpha))))
    return float(values[rank - 1]) if rank <= len(values) else inf


@dataclass(frozen=True, slots=True)
class Calibrator:
    factors: Mapping[str, float]
    epsilon: float = 0.1
    mode: str = "conformal"

    def __post_init__(self) -> None:
        _validate_level(self.epsilon, "epsilon")
        if self.mode not in MODES:
            raise ValueError(f"unknown magnitude decoder {self.mode!r}")
        validate_factors(self.factors)
        object.__setattr__(self, "factors", MappingProxyType(dict(self.factors)))

    def __call__(self, proposal: Proposal, kind: str) -> Token:
        if kind not in CLASSES:
            raise ValueError(f"unknown class {kind!r}")
        if self.mode == "mode":
            value = LATTICE[int(np.argmax(proposal.probs))]
        else:
            value = quantile(proposal.probs, self.epsilon)
            if self.mode == "conformal":
                value *= max(1.0, self.factors.get(kind, 1.0))
        return replace(proposal.token, mag=float(value))


def fit(records: Iterable[Record], alpha: float = 0.1, epsilon: float = 0.1) -> dict[str, float]:
    """Fit class-specific scores before the no-shrink adjustment."""
    _validate_level(epsilon, "epsilon")
    rows = unique_records(records)
    groups: dict[str, list[float]] = {}
    for record in rows:
        prediction = quantile(record.proposal.probs, epsilon)
        groups.setdefault(record.kind, []).append(record.oracle / prediction)
    return {k: order_statistic(scores, alpha) for k, scores in groups.items()}


def _summarize(kind: str, mode: str, target: np.ndarray, pred: np.ndarray) -> dict:
    valid = np.isfinite(target)
    tolerance = np.isclose(target, pred, rtol=1e-12, atol=0.0)
    covered = (pred >= target) | tolerance
    ratio = float((pred[valid] / target[valid]).mean()) if valid.any() else None
    return {
        "kind": kind,
        "mode": mode,
        "n": int(target.size),
        "coverage": float((covered & valid).mean()),
        "extended_coverage": float(covered.mean()),
        "mean_magnitude": encode_number(float(pred.mean())),
        "mean_ratio": encode_number(ratio) if ratio is not None else None,
        "unattainable": int((~valid).sum()),
        "infinite_predictions": int(np.isposinf(pred).sum()),
    }


def evaluate(
    records: Iterable[Record],
    factors: Mapping[str, float],
    epsilon: float = 0.1,
) -> list[dict]:
    rows = unique_records(records)
    kinds = np.array([r.kind for r in rows])
    missing = set(kinds.tolist()) - factors.keys()
    if missing:
        raise ValueError(f"missing calibration factors for {sorted(missing)}")
    target = np.array([r.oracle for r in rows])
    result = []
    for mode in MODES:
        decoder = Calibrator(factors, epsilon, mode)
        pred = np.array([decoder(r.proposal, r.kind).mag for r in rows])
        for kind in CLASSES:
            mask = kinds == kind
            if mask.any():
                result.append(_summarize(kind, mode, target[mask], pred[mask]))
        result.append(_summarize("overall", mode, target, pred))
    return result


def sensitivity(
    train: Iterable[Record],
    test: Iterable[Record],
    alphas: Sequence[float] = (0.2, 0.1, 0.05, 0.02),
    epsilons: Sequence[float] = (0.3, 0.2, 0.1, 0.05),
) -> list[dict]:
    """Refit scores at each epsilon; never use held-out targets to choose a factor."""
    fitting, held = unique_records(train), unique_records(test)
    if {r.key for r in fitting} & {r.key for r in held}:
        raise ValueError("calibration and test records overlap")
    if {r.kind for r in held} - {r.kind for r in fitting}:
        raise ValueError("test set contains uncalibrated classes")
    target = np.array([r.oracle for r in held])
    grid = []
    for epsilon in epsilons:
        _validate_level(epsilon, "epsilon")
        scores: dict[str, list[float]] = {}
        for r in fitting:
            scores.setdefault(r.kind, []).append(r.oracle / quantile(r.proposal.probs, epsilon))
        base = np.array([quantile(r.proposal.probs, epsilon) for r in held])
        for alpha in alphas:
            factors = {k: order_statistic(group, alpha) for k, group in scores.items()}
            pred = base * np.array([max(1.0, factors[r.kind]) for r in held])
            values = _summarize("overall", "conformal", target, pred)
            grid.append({"alpha": alpha, "epsilon": epsilon, "target": 1.0 - alpha, **values})
    return grid
