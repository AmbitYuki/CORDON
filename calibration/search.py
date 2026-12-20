from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import inf

import numpy as np
from numpy.typing import NDArray

from cordon.core import Array, LATTICE

BatchEvaluator = Callable[[NDArray[np.int64], Array], Array]
Trial = tuple[float, float]


@dataclass(frozen=True, slots=True)
class SearchResult:
    oracle: float
    trials: tuple[Trial, ...]

    @property
    def monotone(self) -> bool | None:
        """A complete Boolean audit requires evaluation of every lattice point."""
        signs = [value >= 0 for _, value in sorted(self.trials)]
        if any(left and not right for left, right in zip(signs, signs[1:])):
            return False
        return True if len(signs) == len(LATTICE) else None


def batch_search(
    count: int, evaluate: BatchEvaluator, *, exhaustive: bool = False
) -> list[SearchResult]:
    """Return the first safe magnitude or +inf for each row of a batched oracle."""
    if count < 1:
        raise ValueError("count must be positive")
    lattice = np.asarray(LATTICE)
    trials: list[list[Trial]] = [[] for _ in range(count)]
    lower = np.zeros(count, dtype=np.int64)
    upper = np.full(count, len(lattice), dtype=np.int64)

    def query(rows: NDArray[np.int64], indices: NDArray[np.int64]) -> NDArray[np.bool_]:
        magnitudes = lattice[indices]
        clearance = np.asarray(evaluate(rows, magnitudes), dtype=float)
        if clearance.shape != rows.shape or not np.all(np.isfinite(clearance)):
            raise ValueError("expected one finite minimum clearance per requested scene")
        for row, mag, value in zip(rows, magnitudes, clearance, strict=True):
            trials[row].append((float(mag), float(value)))
        return clearance >= 0.0

    if exhaustive:
        rows = np.arange(count, dtype=np.int64)
        for index in range(len(lattice)):
            safe = query(rows, np.full_like(rows, index))
            upper[safe] = np.minimum(upper[safe], index)
    else:
        while np.any(lower < upper):
            rows = np.flatnonzero(lower < upper)
            mid = (lower[rows] + upper[rows]) // 2
            safe = query(rows, mid)
            lower[rows[~safe]] = mid[~safe] + 1
            upper[rows[safe]] = mid[safe]

    result = np.append(lattice, inf)[upper]
    return [
        SearchResult(float(value), tuple(trace))
        for value, trace in zip(result, trials, strict=True)
    ]


def lattice_search(
    rollout: Callable[[float, int], float],
    seed: int,
    rollouts: int = 10,
    *,
    exhaustive: bool = False,
) -> SearchResult:
    """Evaluate a user-supplied closed loop on the same random seeds at every magnitude."""
    if rollouts < 1:
        raise ValueError("rollouts must be positive")
    seeds = tuple(map(int, np.random.SeedSequence(seed).generate_state(rollouts, dtype=np.uint64)))

    def evaluate(rows: NDArray[np.int64], magnitudes: Array) -> Array:
        values = np.array([rollout(float(magnitudes[0]), s) for s in seeds])
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite clearance in rollout")
        return np.array([values.min()])

    return batch_search(1, evaluate, exhaustive=exhaustive)[0]
