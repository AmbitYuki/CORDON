from __future__ import annotations

from functools import lru_cache

import clarabel
import numpy as np
from scipy import sparse

from ..core import Array


@lru_cache(maxsize=16)
def settings(max_iterations: int) -> clarabel.DefaultSettings:
    options = clarabel.DefaultSettings()
    options.verbose = False
    options.max_iter = max_iterations
    options.max_threads = 1
    options.tol_gap_abs = 1e-7
    options.tol_gap_rel = 1e-7
    options.tol_feas = 1e-8
    return options


def solve(
    hessian: sparse.csc_matrix,
    linear: Array,
    rows: sparse.csc_matrix,
    bound: Array,
    cones: list,
    iterations: int,
) -> tuple[str, Array | None]:
    problem = clarabel.DefaultSolver(hessian, linear, rows, bound, cones, settings(iterations))
    solution = problem.solve()
    status = str(solution.status)
    if status in ("Solved", "AlmostSolved"):
        values = np.asarray(solution.x)
        if np.isfinite(values).all():
            return status, values
        return "NonFinite", None
    return status, None


def bounded(vec: Array, radius: float) -> Array:
    length = float(np.linalg.norm(vec))
    if length <= radius:
        return vec.copy()
    return vec * (radius / length)
