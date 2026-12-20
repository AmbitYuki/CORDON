from __future__ import annotations

from dataclasses import dataclass
from math import dist, sqrt

import clarabel
import numpy as np
from scipy import sparse

from ..core import Array, Entity, Obstacle
from .config import ControlConfig
from .conic import bounded, solve


@dataclass(frozen=True, slots=True)
class BarrierRows:
    ids: tuple[str, ...]
    normals: Array
    offsets: Array
    h: Array
    h_dot: Array
    degenerate: tuple[str, ...]

    def residuals(self, action: Array) -> Array:
        return self.normals @ action + self.offsets


@dataclass(frozen=True, slots=True)
class FilterResult:
    u: Array
    feasible: bool
    status: str
    min_residual: float
    min_h: float
    min_psi: float
    constraints: int
    correction: float
    limiting_id: str | None


def barrier_rows(
    ego: Entity, obstacles: tuple[Obstacle, ...], config: ControlConfig
) -> BarrierRows:
    """Affine rows A u + b >= 0 for locally frozen Q (Eqs. 17–18)."""
    floors = [
        o
        for o in obstacles
        if o.floor and o.id != ego.id and dist(ego.pos, o.pos) <= config.filter_range
    ]
    if not floors:
        empty = np.empty(0)
        return BarrierRows((), np.empty((0, 3)), empty, empty, empty, ())
    r = ego.pos - np.asarray([o.pos for o in floors])
    w = ego.vel - np.asarray([o.vel for o in floors])
    acc = np.asarray([o.acc for o in floors])
    q = np.asarray([o.q for o in floors])
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite physical floor")
    if np.any(np.abs(q - q.transpose(0, 2, 1)) > 1e-10):
        raise ValueError("The physical floor must be symmetric")
    try:
        chol = np.linalg.cholesky(q)
    except np.linalg.LinAlgError as exc:
        raise ValueError("The physical floor must be positive definite") from exc
    whitened = np.linalg.solve(chol, np.stack((r, w), axis=-1))
    y, dy = whitened[..., 0], whitened[..., 1]
    length = np.linalg.norm(y, axis=1)
    singular = length <= 1e-9
    unit = y / np.maximum(length, 1e-9)[:, None]
    if singular.any():
        for k in np.flatnonzero(singular):
            speed = np.linalg.norm(dy[k])
            unit[k] = -dy[k] / speed if speed > 1e-9 else np.array([1.0, 0.0, 0.0])
    normal = np.linalg.solve(chol.transpose(0, 2, 1), unit[..., None])[..., 0]
    h = length - 1
    h_dot = np.einsum("ij,ij->i", unit, dy)
    transverse = dy - h_dot[:, None] * unit
    curvature = np.einsum("ij,ij->i", transverse, transverse) / np.maximum(length, 1e-9)
    curvature[singular] = 0.0
    offsets = (
        curvature
        - np.einsum("ij,ij->i", normal, acc)
        + (config.alpha1 + config.alpha2) * h_dot
        + config.alpha1 * config.alpha2 * h
    )
    ids = tuple(o.id for o in floors)
    return BarrierRows(
        ids, normal, offsets, h, h_dot, tuple(ids[i] for i in np.flatnonzero(singular))
    )


def _project(
    reference: Array, normals: Array, offsets: Array, config: ControlConfig, emergency: bool
) -> tuple[str, Array | None]:
    count = len(offsets)
    n = 4 if emergency else 3
    a = np.zeros((count + 4, n))
    a[:count, :3] = -normals
    a[-3:, :3] = -np.eye(3)
    b = np.concatenate((offsets, [config.amax, 0.0, 0.0, 0.0]))
    if emergency:
        a[:count, 3] = -1
        diagonal = np.array([1e-7, 1e-7, 1e-7, 0.0])
        linear = np.array([0.0, 0.0, 0.0, 1.0])
    else:
        diagonal = np.ones(3)
        linear = -reference
    cones = [clarabel.NonnegativeConeT(count), clarabel.SecondOrderConeT(4)]
    return solve(
        sparse.diags(diagonal, format="csc"),
        linear,
        sparse.csc_matrix(a),
        b,
        cones,
        config.max_solver_iterations,
    )


def _one_plane(
    reference: Array, normals: Array, offsets: Array, radius: float, tol: float
) -> tuple[str, Array | None]:
    """Projection onto a violated half-space intersected with the acceleration ball."""
    lengths = np.linalg.norm(normals, axis=1)
    best_possible = offsets + radius * lengths
    if best_possible.min() < -tol:
        index = int(np.argmin(best_possible))
        endpoint = radius * normals[index] / lengths[index]
        if (normals @ endpoint + offsets).min() >= best_possible[index] - tol:
            return "Minimax", endpoint
        return "PrimalInfeasible", None
    current = bounded(reference, radius)
    index = int(np.argmin((normals @ current + offsets) / lengths))
    direction = normals[index] / lengths[index]
    distance = min(radius, -offsets[index] / lengths[index])
    tangent = reference - direction * (direction @ reference)
    disk_radius = sqrt(max(0.0, radius**2 - distance**2))
    candidate = direction * distance + bounded(tangent, disk_radius)
    if (normals @ candidate + offsets).min() >= -tol:
        return "Projected", candidate
    return "MultipleActive", None


def filter_action(
    ego: Entity, reference: Array, obstacles: tuple[Obstacle, ...], config: ControlConfig
) -> FilterResult:
    """Project the command onto the ball and barrier half-spaces in Eq. (19)."""
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (3,) or not np.isfinite(reference).all():
        raise ValueError("Expected a finite three-dimensional command")
    action = bounded(reference, config.amax)
    rows = barrier_rows(ego, obstacles, config)
    if not rows.ids:
        return FilterResult(
            action, True, "Unconstrained", np.inf, np.inf, np.inf, 0, dist(reference, action), None
        )
    status = "Direct"
    if rows.residuals(action).min() < -config.tolerance:
        bounds = config.amax * np.linalg.norm(rows.normals, axis=1)
        active = rows.offsets < bounds
        a, b = rows.normals[active], rows.offsets[active]
        status, x = _one_plane(reference, a, b, config.amax, config.tolerance)
        if status == "MultipleActive":
            status, x = _project(reference, a, b, config, False)
        if x is not None:
            action = bounded(x, config.amax)
        if x is None or (status != "Minimax" and rows.residuals(action).min() < -config.tolerance):
            fallback, y = _project(reference, a, b, config, True)
            if y is not None:
                action = bounded(y[:3], config.amax)
                status = "Minimax"
            else:
                status = f"{status}/Emergency{fallback}"
                k = int(np.argmin(rows.residuals(action)))
                action = config.amax * rows.normals[k] / np.linalg.norm(rows.normals[k])
    residual = rows.residuals(action)
    limited = int(np.argmin(residual))
    min_residual = float(residual[limited])
    feasible = min_residual >= -config.tolerance and not rows.degenerate
    if rows.degenerate:
        status = "DegenerateFloor"
    return FilterResult(
        action,
        feasible,
        status,
        min_residual,
        float(rows.h.min()),
        float((rows.h_dot + config.alpha1 * rows.h).min()),
        len(rows.ids),
        dist(reference, action),
        rows.ids[limited],
    )
