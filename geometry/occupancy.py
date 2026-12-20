from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage

from ..core import Array, Obstacle
from .config import GeometryConfig


class VoxelGraph:
    """Time-layered lattice with a frozen terminal layer for long missions."""

    def __init__(
        self, start: Array, goal: Array, fixed: Sequence[Obstacle], config: GeometryConfig
    ) -> None:
        self.start = start
        self.goal = goal
        self.config = config
        self.indices = np.unique(np.rint(np.linspace(0, config.horizon, config.slices)).astype(int))
        self.times = self.indices * config.step
        lo = np.minimum(start, goal) - config.margin
        hi = np.maximum(start, goal) + config.margin
        lo[2], hi[2] = config.zlo, config.zhi
        counts = np.ceil((hi - lo) / config.spacing).astype(int) + 1
        if np.prod(counts.astype(float) + 2) * len(self.times) > 8_000_000:
            raise ValueError("occupancy graph too large for configured spacing")
        self.axes = tuple(
            np.unique(
                np.r_[
                    np.linspace(lo[k], hi[k], counts[k]),
                    np.clip([start[k], goal[k]], lo[k], hi[k]),
                ]
            )
            for k in range(3)
        )
        self.source = tuple(
            int(np.argmin(np.abs(axis - start[k]))) for k, axis in enumerate(self.axes)
        )
        self.sink = tuple(
            int(np.argmin(np.abs(axis - goal[k]))) for k, axis in enumerate(self.axes)
        )
        self.shape = tuple(map(len, self.axes))
        self.fixed = np.zeros((len(self.times), *self.shape), dtype=bool)
        self._occupy(self.fixed, fixed)

    def _occupy(self, blocked: np.ndarray, obstacles: Sequence[Obstacle]) -> None:
        if not obstacles:
            return
        positions = np.stack([o.pos for o in obstacles])
        velocities = np.stack([o.vel for o in obstacles])
        matrices = np.stack([o.q for o in obstacles])
        dynamic = np.any(velocities != 0.0, axis=1) | np.array(
            [o.future_q is not None for o in obstacles]
        )
        flat = blocked.reshape(len(self.times), -1)
        if not dynamic.all():
            occupied, _ = self._rasterize(positions[~dynamic], matrices[~dynamic])
            flat[:, occupied] = True
        if not dynamic.any():
            return
        t = self.times[:, None, None]
        centers = positions[dynamic] + t * velocities[dynamic]
        q = np.broadcast_to(matrices[dynamic], (*centers.shape, 3)).copy()
        moving = np.flatnonzero(dynamic)
        for col, idx in enumerate(moving):
            prediction = obstacles[idx].future_q
            if prediction is not None:
                q[1:, col] = prediction[self.indices[1:] - 1]
        occupied, labels = self._rasterize(centers.reshape(-1, 3), q.reshape(-1, 3, 3))
        flat[labels // len(moving), occupied] = True

    def _rasterize(self, centers: Array, q: Array) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate quadratic forms only in per-ellipsoid axis-aligned boxes."""
        half = np.sqrt(np.diagonal(q, axis1=-2, axis2=-1))
        lo = np.column_stack(
            [axis.searchsorted(centers[:, i] - half[:, i]) for i, axis in enumerate(self.axes)]
        )
        hi = np.column_stack(
            [
                axis.searchsorted(centers[:, i] + half[:, i], side="right")
                for i, axis in enumerate(self.axes)
            ]
        )
        sizes = hi - lo
        volumes = np.prod(sizes, axis=1)
        rows = np.repeat(np.arange(len(centers)), volumes)
        offsets = np.arange(rows.size) - (np.cumsum(volumes) - volumes)[rows]
        x, remainder = np.divmod(offsets, sizes[rows, 1] * sizes[rows, 2])
        y, z = np.divmod(remainder, sizes[rows, 2])
        ijk = lo[rows] + np.column_stack((x, y, z))
        points = np.column_stack([axis[ijk[:, i]] for i, axis in enumerate(self.axes)])
        delta = points - centers[rows]
        w = np.linalg.inv(q)
        norms = np.einsum("ni,nij,nj->n", delta, w[rows], delta)
        inside = norms < 1.0
        return np.ravel_multi_index(ijk[inside].T, self.shape), rows[inside]

    def reachable(self, extra: Sequence[Obstacle]) -> bool:
        blocked = self.fixed.copy() if extra else self.fixed
        self._occupy(blocked, extra)
        if blocked[0][self.source] or blocked[-1][self.sink]:
            return False
        components, _ = ndimage.label(~blocked[-1])
        target_component = components[self.sink]
        if (
            components[self.source] == target_component
            and not blocked[(slice(None), *self.source)].any()
        ):
            return True
        if not np.any(blocked != blocked[0]):
            return False
        reached = np.zeros(self.shape, dtype=bool)
        reached[self.source] = True
        for i, interval in enumerate(np.diff(self.times), start=1):
            moves = max(1, int(np.ceil(self.config.grid_speed * interval / self.config.spacing)))
            free = ~blocked[i]
            reached = ndimage.binary_dilation(reached, iterations=moves, mask=free) & free
            if not reached.any():
                return False
            if reached[self.sink]:
                return True
        return bool((components[reached] == target_component).any())
