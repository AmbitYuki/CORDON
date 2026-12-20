from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import hypot, pi, sin, sqrt

import numpy as np
from scipy.special import chdtri

from ..core import Array, Entity, Token
from .config import GeometryConfig

PROFILES = {
    "iso": np.array([1.0, 1.0, 1.0]),
    "long": np.array([1.6, 1.0, 1.0]),
    "wide": np.array([1.0, 1.6, 1.0]),
    "flat": np.array([1.0, 1.0, 0.6]),
}
_EYE = np.eye(3)


@lru_cache(maxsize=32)
def _chi_square(confidence: float) -> float:
    return float(chdtri(3.0, 1.0 - confidence))


def minkowski_outer(a: Array, b: Array) -> Array:
    """Trace-minimizing outer ellipsoid of the sum, batched on leading axes."""
    ta = np.trace(a, axis1=-2, axis2=-1)
    tb = np.trace(b, axis1=-2, axis2=-1)
    positive = (ta > 0.0) & (tb > 0.0)
    beta = np.sqrt(np.divide(ta, tb, out=np.ones(np.shape(positive)), where=positive))
    result = (1.0 + 1.0 / beta)[..., None, None] * a + (1.0 + beta)[..., None, None] * b
    return np.where(positive[..., None, None], result, a + b)


def _physical_extent(entity: Entity, config: GeometryConfig) -> Array:
    if entity.kind != "gate":
        return entity.extent
    if entity.aperture <= 0 or not np.isfinite(entity.aperture):
        raise ValueError("gate must have positive aperture diameter")
    midline_radius = 0.5 * entity.aperture + config.tube
    arc_bound = 2.0 * midline_radius * sin(pi / (2.0 * config.beads))
    return (config.tube + arc_bound) ** 2 * _EYE


def gate_centers(entity: Entity, config: GeometryConfig) -> Array:
    """Centers around the rim in the plane orthogonal to the supplied normal."""
    n = np.asarray(entity.normal, dtype=float)
    length = np.linalg.norm(n)
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("invalid gate normal")
    n = n / length
    u = np.cross(n, _EYE[np.argmin(np.abs(n))])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    angles = 2 * pi * np.arange(config.beads)[:, None] / config.beads
    radius = 0.5 * entity.aperture + config.tube
    return entity.pos + radius * (np.cos(angles) * u + np.sin(angles) * v)


def _checked_matrices(entity: Entity, config: GeometryConfig) -> Array:
    stack = np.asarray(
        (_physical_extent(entity, config), entity.cov, entity.vel_cov, entity.acc_cov),
        dtype=float,
    )
    if stack.shape != (4, 3, 3) or not np.isfinite(stack).all():
        raise ValueError(f"invalid matrices for {entity.id}")
    if np.max(np.abs(stack - stack.transpose(0, 2, 1))) > 1e-10:
        raise ValueError(f"matrices must be symmetric for {entity.id}")
    eigenvalues = np.linalg.eigvalsh(stack)
    if eigenvalues[0, 0] <= 0 or eigenvalues[1:, 0].min() < -1e-12:
        raise ValueError(f"invalid extent or covariance for {entity.id}")
    return 0.5 * (stack + stack.transpose(0, 2, 1))


def floor_series(entity: Entity, config: GeometryConfig, times: Array) -> Array:
    extent, cp, cv, ca = _checked_matrices(entity, config)
    h = times[:, None, None]
    covariance = cp + h**2 * cv + h * ca
    uncertain = minkowski_outer(extent, _chi_square(config.confidence) * covariance)
    return minkowski_outer(uncertain, (config.radius + config.tracking) ** 2 * _EYE)


def floor_matrix(entity: Entity, config: GeometryConfig, lookahead: float = 0.0) -> Array:
    """Physics floor at a look-ahead in seconds. For a gate this is one bead."""
    if not np.isfinite(lookahead) or lookahead < 0:
        raise ValueError("lookahead must be finite and nonnegative")
    return floor_series(entity, config, np.array([lookahead]))[0]


def cap_matrix(q_floor: Array, cap: float) -> Array:
    return sqrt(3.0) * cap**2 * np.linalg.eigvalsh(q_floor)[-1] * _EYE


def _body_basis(floors: Array) -> Array:
    values, axes = np.linalg.eigh(floors)
    axes = axes[:, :, ::-1].copy()
    axes[np.linalg.det(axes) < 0, :, -1] *= -1
    spherical = values[:, -1] - values[:, 0] <= 1e-12 * values[:, -1]
    axes[spherical] = _EYE
    return axes


def _frames(entity: Entity, floors: Array, frame: str, threshold: float) -> Array:
    vx, vy = entity.vel[:2]
    speed = hypot(vx, vy)
    if frame == "body" or (frame == "heading" and speed < threshold):
        return _body_basis(floors)
    if frame != "heading":
        raise ValueError(f"unknown frame {frame!r}")
    x, y = vx / speed, vy / speed
    return np.array([[[x, -y, 0.0], [y, x, 0.0], [0.0, 0.0, 1.0]]])


@dataclass(frozen=True, slots=True)
class Majorant:
    basis: Array
    diagonal: Array

    @classmethod
    def build(cls, entity: Entity, floors: Array, frame: str, config: GeometryConfig) -> Majorant:
        reference = floors if config.dominance else entity.extent[None, ...]
        basis = _frames(entity, reference, frame, config.heading_threshold)
        rotated = basis.transpose(0, 2, 1) @ reference @ basis
        if not config.dominance:
            return cls(basis, np.diagonal(rotated, axis1=-2, axis2=-1))
        return cls(basis, np.abs(rotated).sum(axis=-1))

    def expand(self, mu: Array) -> Array:
        principal = self.diagonal * np.square(mu)
        q = (self.basis * principal[:, None, :]) @ self.basis.transpose(0, 2, 1)
        return 0.5 * (q + q.transpose(0, 2, 1))


def multipliers(token: Token, cap: float, *, dominance: bool = True) -> Array:
    if token.shape not in PROFILES or np.isnan(token.mag):
        raise ValueError("invalid shape or magnitude")
    if not dominance:
        return np.minimum(max(1.0, token.mag) * PROFILES[token.shape], cap)
    return np.clip(token.mag * PROFILES[token.shape], 1.0, cap)


def compile_matrix(entity: Entity, q_floor: Array, token: Token, config: GeometryConfig) -> Array:
    """Compile a calibrated record against the current floor, before TTL decay."""
    if token.id != entity.id:
        raise ValueError("token and entity identifiers must match")
    if entity.kind == "gate":
        return q_floor.copy()
    mu = multipliers(token, config.cap_for(entity.kind), dominance=config.dominance)
    return Majorant.build(entity, q_floor[None, ...], token.frame, config).expand(mu)[0]
