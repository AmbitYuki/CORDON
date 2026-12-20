from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import Array, Entity, Obstacle
from .config import ControlConfig
from .kinematics import Envelope


@dataclass(frozen=True, slots=True)
class Supports:
    stages: np.ndarray
    normals: Array
    rhs: Array
    soft: np.ndarray
    penalties: Array

    def margins(self, positions: Array) -> Array:
        return np.einsum("ij,ij->i", self.normals, positions[self.stages]) - self.rhs


@dataclass(frozen=True, slots=True)
class Predictions:
    stages: np.ndarray
    centers: Array
    q: Array
    soft: np.ndarray
    penalties: Array

    def distance2(self, positions: Array) -> Array:
        r = positions[self.stages] - self.centers
        wr = np.linalg.solve(self.q, r[..., None])[..., 0]
        return np.einsum("ij,ij->i", r, wr)

    def supports(self, nominal: Array, start: Array) -> Supports:
        """Supporting planes of each ellipsoid, valid on one side of its exterior."""
        r = nominal[self.stages] - self.centers
        degenerate = np.einsum("ij,ij->i", r, r) < 1e-16
        if degenerate.any():
            r[degenerate] = start - self.centers[degenerate]
            r[np.einsum("ij,ij->i", r, r) < 1e-16] = (1.0, 0.0, 0.0)
        gradient = np.linalg.solve(self.q, r[..., None])[..., 0]
        n = gradient / np.linalg.norm(gradient, axis=1)[:, None]
        support = np.sqrt(np.einsum("ij,ijk,ik->i", n, self.q, n))
        rhs = np.einsum("ij,ij->i", n, self.centers) + support
        return Supports(self.stages, n, rhs, self.soft, self.penalties)

    def detour(self, ego: Entity, sight: Array) -> Array:
        distance = self.distance2(sight)
        indices = np.where(distance < 0.995)[0]
        if not len(indices):
            return sight
        first = int(indices[np.argmin(self.stages[indices])])
        k = self.stages[first]
        direction = sight[-1] - ego.pos
        tangent = np.array([-direction[1], direction[0], 0.0])
        length = float(np.linalg.norm(tangent))
        if length < 1e-8:
            return sight
        tangent /= length
        offset = float((sight[k] - self.centers[first]) @ tangent)
        width = np.sqrt(tangent @ self.q[first] @ tangent)
        if offset < -0.05:
            tangent = -tangent
        scale = np.minimum(1.0, (np.arange(len(sight)) + 1) / (k + 1))
        return sight + scale[:, None] * tangent * max(0.0, 1.15 * width - abs(offset))


def predict(
    ego: Entity,
    obstacles: tuple[Obstacle, ...],
    times: Array,
    envelope: Envelope,
    config: ControlConfig,
) -> Predictions | None:
    """Cull only pairs outside both relevant kinematic bounds' intersection."""
    objects = [o for o in obstacles if o.id != ego.id]
    if not objects:
        return None
    p = np.asarray([o.pos for o in objects])
    v = np.asarray([o.vel for o in objects])
    centers = p[:, None, :] + times[None, :, None] * v[:, None, :]
    q = np.empty((len(objects), len(times), 3, 3))
    q[:] = np.asarray([o.q for o in objects])[:, None]
    for k, o in enumerate(objects):
        if o.future_q is not None:
            if o.future_q.shape != q[k].shape:
                raise ValueError(f"Invalid future_q shape for {o.id}, expected {q[k].shape}")
            q[k] = o.future_q
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite predicted obstacle shape")
    radius = np.sqrt(np.abs(q).sum(axis=-1).max(axis=-1))
    r = centers - ego.pos
    initial_speed = np.linalg.norm(ego.vel)
    reach = np.cumsum(envelope.speed) * config.step + 0.5 * config.step * (
        initial_speed - envelope.speed
    )
    within_speed = (
        np.einsum("ijk,ijk->ij", r, r) <= (radius + reach + config.tolerance * times + 1e-8) ** 2
    )
    residual = r - times[None, :, None] * ego.vel
    within_accel = (
        np.einsum("ijk,ijk->ij", residual, residual)
        <= (radius + 0.5 * (config.amax + config.tolerance) * times**2 + 1e-8) ** 2
    )
    ids, stages = np.nonzero(within_speed & within_accel)
    if not len(stages):
        return None
    soft = np.asarray([not (o.floor or o.hard) for o in objects])[ids]
    tiers = np.asarray([o.tier for o in objects])[ids[soft]]
    penalties = np.asarray(config.tier_costs)[tiers]
    return Predictions(stages, centers[ids, stages], q[ids, stages], soft, penalties)
