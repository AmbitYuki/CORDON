from __future__ import annotations

from collections.abc import Sequence
from math import inf, sqrt

import numpy as np
from scipy.optimize import brentq

from ..core import Array, Entity
from .config import WorldConfig


def _dot(a: Array, b: Array) -> Array:
    return np.einsum("...j,...j->...", a, b)


def segment_norm(start: Array, change: Array) -> Array:
    t = np.clip(-_dot(start, change) / np.maximum(1e-30, _dot(change, change)), 0.0, 1.0)
    closest = start + t[..., None] * change
    return np.sqrt(_dot(closest, closest))


def segment_ellipsoid_distance(start: Array, change: Array, axes_squared: Array) -> float:
    """Euclidean distance from a segment in principal coordinates to a solid ellipsoid."""
    a, b, c = map(float, axes_squared)
    x, y, z = map(float, start)
    u, v, w = map(float, change)

    def evaluate(lam: float, distance: bool = False) -> float:
        p, q, r = 1.0 / (a + lam), 1.0 / (b + lam), 1.0 / (c + lam)
        den = p * u * u + q * v * v + r * w * w
        t = -(p * u * x + q * v * y + r * w * z) / den if den else 0.0
        t = min(1.0, max(t, 0.0))
        px, py, pz = (x + t * u) * p, (y + t * v) * q, (z + t * w) * r
        if distance:
            return lam * sqrt(px * px + py * py + pz * pz)
        return a * px * px + b * py * py + c * pz * pz - 1.0

    if evaluate(0.0) <= 0:
        return 0.0
    upper = sqrt(
        max(a, b, c) * max(x * x + y * y + z * z, (x + u) ** 2 + (y + v) ** 2 + (z + w) ** 2)
    )
    multiplier = brentq(evaluate, 0.0, upper, xtol=1.0e-13, rtol=1.0e-12)
    return evaluate(multiplier, distance=True)


def _stationary_ring_distance(
    point: Array,
    step: Array,
    normal: Array,
    radius: float,
) -> float:
    r = point - normal * (point @ normal)
    s = step - normal * (step @ normal)
    a, b, c = r @ r, r @ s, s @ s
    d, e = point @ step, step @ step
    coefficients = np.convolve([a, 2 * b, c], [d * d, 2 * d * e, e * e])
    coefficients[:3] -= radius**2 * np.array([b * b, 2 * b * c, c * c])
    candidates = [0.0, 1.0]
    if c > 0:
        candidates.append(float(np.clip(-b / c, 0.0, 1.0)))
    if e > 0:
        candidates.append(float(np.clip(-d / e, 0.0, 1.0)))
    candidates.extend(
        float(x.real)
        for x in np.roots(coefficients[::-1])
        if abs(x.imag) <= 1.0e-6 and 0 < x.real < 1
    )
    segments = point + np.array(candidates)[:, None] * step
    axial = segments @ normal
    radial = np.linalg.norm(segments - axial[:, None] * normal, axis=1)
    return float(np.min(np.hypot(axial, radial - radius)))


class RingMonitor:
    def __init__(self, gates: Sequence[Entity], config: WorldConfig):
        self.ids = tuple(g.id for g in gates)
        self._centers = np.array([g.pos for g in gates])
        self._normals = np.array([g.normal for g in gates])
        self._opening = np.array([g.aperture for g in gates]) / 2
        self._radius = self._opening + config.gate_tube
        self._inflation = config.gate_tube + config.radius
        self._body = config.radius
        self._occupied = np.zeros(len(gates), dtype=bool)
        self.conflicts = 0

    def inspect(
        self,
        start: Array,
        end: Array,
        uid: tuple[str, ...],
        passed: dict[str, set[str]],
    ) -> float:
        if not self.ids:
            return inf
        a = start[:, None, :] - self._centers
        b = end[:, None, :] - self._centers
        da, db = _dot(a, self._normals), _dot(b, self._normals)
        ra = a - da[..., None] * self._normals
        rb = b - db[..., None] * self._normals
        ma, mb = np.sqrt(_dot(ra, ra)), np.sqrt(_dot(rb, rb))
        occupied = ((abs(db) <= self._inflation) & (mb < self._opening)).sum(axis=0) >= 2
        self.conflicts += int(np.count_nonzero(occupied & ~self._occupied))
        self._occupied = occupied
        crossings = []
        for i, k in np.argwhere((da < 0.0) & (db >= 0.0)):
            f = -da[i, k] / (db[i, k] - da[i, k])
            radius = np.linalg.norm(ra[i, k] + f * (rb[i, k] - ra[i, k]))
            if radius + self._body < self._opening[k]:
                crossings.append((f, i, k))
        for _, i, k in sorted(crossings):
            if len(passed[uid[i]]) == k:
                passed[uid[i]].add(self.ids[k])
        best = float(
            min(np.hypot(da, ma - self._radius).min(), np.hypot(db, mb - self._radius).min())
        )
        step = b - a
        delta_r = rb - ra
        norm_r = np.sqrt(_dot(delta_r, delta_r))
        derivative_a = np.divide(_dot(ra, delta_r), ma, out=-norm_r.copy(), where=ma > 1.0e-14)
        derivative_b = np.divide(_dot(rb, delta_r), mb, out=norm_r.copy(), where=mb > 1.0e-14)
        lower = _dot(a, step) - self._radius * derivative_b
        upper = _dot(b, step) - self._radius * derivative_a
        possible = (
            (lower < 0) & (upper > 0) & (np.minimum(abs(da), abs(db)) <= best + np.abs(db - da))
        )
        for i, k in np.argwhere(possible):
            best = min(
                best,
                _stationary_ring_distance(a[i, k], step[i, k], self._normals[k], self._radius[k]),
            )
        return best - self._inflation


class Contacts:
    def __init__(self, ids: tuple[str, ...], entities: dict[str, Entity], config: WorldConfig):
        self._ids = ids
        self._body = config.radius
        self._i, self._j = np.triu_indices(len(ids), k=1)
        gates = sorted((e for e in entities.values() if e.kind == "gate"), key=lambda e: e.pos[0])
        self.gates = RingMonitor(gates, config)
        solids = [e for e in entities.values() if e.kind in {"ground", "building", "intruder"}]
        self.solids = tuple(e.id for e in solids)
        if solids:
            self._squares, self._basis = np.linalg.eigh(np.array([e.extent for e in solids]))
            self._cover = np.sqrt(self._squares[:, -1])

    def inspect(
        self,
        before: Array,
        after: Array,
        solids_before: Array,
        solids_after: Array,
        passed: dict[str, set[str]],
    ) -> float:
        best = self.gates.inspect(before, after, self._ids, passed)
        if self._i.size:
            start = before[self._i] - before[self._j]
            change = after[self._i] - after[self._j] - start
            best = min(best, float(segment_norm(start, change).min()) - 2 * self._body)
        if not self.solids or best <= 0:
            return best
        start = before[:, None] - solids_before
        change = (after - before)[:, None] - (solids_after - solids_before)
        lower = segment_norm(start, change) - self._cover - self._body
        for index in lower.ravel().argsort():
            i, k = divmod(int(index), len(self.solids))
            if lower[i, k] >= best or best <= 0:
                break
            distance = segment_ellipsoid_distance(
                start[i, k] @ self._basis[k], change[i, k] @ self._basis[k], self._squares[k]
            )
            best = min(best, distance - self._body)
        return best
