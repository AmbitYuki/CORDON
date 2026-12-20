from __future__ import annotations

import clarabel
import numpy as np
from scipy import sparse

from ..core import Array, Entity
from .conic import solve
from .kinematics import Kinematics, Envelope, Trajectory
from .support import Supports


def _diagonal(values: Array) -> sparse.csc_matrix:
    n = len(values)
    indices = np.arange(n + 1, dtype=np.int32)
    return sparse.csc_matrix((values, indices[:-1], indices), shape=(n, n))


class HorizonProgram:
    """Sparse zero-order-hold double integrator with speed and input Lorentz cones."""

    def __init__(self, motion: Kinematics):
        self.motion = motion
        cfg = motion.cfg
        h, dt = cfg.horizon, cfg.step
        size = 3 * h
        self.width = 3 * size
        identity = sparse.eye(size)
        lag = (
            sparse.diags(np.ones(size - 3), -3, shape=(size, size))
            if h > 1
            else sparse.csr_matrix((3, 3))
        )
        difference = identity - lag
        z = sparse.eye(size, format="csr")[2::3]
        ball = sparse.kron(sparse.eye(h), np.vstack((np.zeros(3), -np.eye(3))), format="csr")
        self.matrix = sparse.bmat(
            [
                [difference, -dt * lag, -0.5 * dt**2 * identity],
                [None, difference, -dt * identity],
                [-z, None, None],
                [z, None, None],
                [None, ball, None],
                [None, None, ball],
            ],
            format="csr",
        )
        self.bound = np.zeros(16 * h)
        self.bound[7 * h : 8 * h] = cfg.zhi
        self.bound[12 * h :: 4] = cfg.amax
        self.diag = np.repeat(np.r_[motion.wp, motion.wv, np.full(h, cfg.effort_cost)], 3)
        self.hessian = _diagonal(self.diag)
        self.cones = [clarabel.ZeroConeT(6 * h), clarabel.NonnegativeConeT(2 * h)]
        self.cones.extend(clarabel.SecondOrderConeT(4) for _ in range(2 * h))

    def _augment(self, planes: Supports) -> sparse.csc_matrix:
        n = len(planes.stages)
        count = int(planes.soft.sum())
        base = self.matrix
        offsets = np.cumsum(3 + planes.soft, dtype=np.int32)
        rows = (offsets - 3 - planes.soft)[:, None] + np.arange(3)
        cols = np.empty(3 * n + 2 * count, dtype=np.int32)
        vals = np.full(len(cols), -1.0, dtype=float)
        vals[rows] = -planes.normals
        cols[rows] = 3 * planes.stages[:, None] + np.arange(3)
        slacks = self.width + np.arange(count)
        cols[offsets[planes.soft] - 1] = slacks
        cols[3 * n + count :] = slacks
        ptr = np.concatenate(
            (
                base.indptr,
                base.nnz + offsets,
                base.nnz + 3 * n + count + np.arange(1, count + 1, dtype=np.int32),
            )
        )
        matrix = sparse.csr_matrix(
            (np.concatenate((base.data, vals)), np.concatenate((base.indices, cols)), ptr),
            shape=(base.shape[0] + n + count, self.width + count),
        )
        return matrix.tocsc()

    def run(
        self,
        ego: Entity,
        reference: Array,
        velocity: Array,
        envelope: Envelope,
        planes: Supports | None,
    ) -> tuple[str, Trajectory | None, float]:
        motion = self.motion
        cfg = motion.cfg
        h = cfg.horizon
        bound = self.bound.copy()
        bound[:3] = ego.pos + cfg.step * ego.vel
        bound[3 * h : 3 * h + 3] = ego.vel
        bound[6 * h : 7 * h] = -envelope.altitude
        bound[8 * h : 12 * h : 4] = envelope.speed
        count = len(planes.penalties) if planes is not None else 0
        linear = np.zeros(self.width + count)
        linear[: 3 * h] = -(motion.wp[:, None] * reference).ravel()
        linear[3 * h : 6 * h] = -(motion.wv[:, None] * velocity).ravel()
        hessian = self.hessian
        if planes is None:
            matrix = self.matrix.tocsc()
            cones = self.cones
        else:
            matrix = self._augment(planes)
            bound = np.concatenate((bound, -planes.rhs, np.zeros(count)))
            if count:
                hessian = _diagonal(np.concatenate((self.diag, planes.penalties)))
            cones = self.cones + [clarabel.NonnegativeConeT(len(planes.stages) + count)]
        status, x = solve(hessian, linear, matrix, bound, cones, cfg.max_solver_iterations)
        if x is None:
            return status, None, 0.0
        traj = motion.integrate(ego, x[6 * h : 9 * h].reshape(h, 3))
        slack = x[self.width :]
        if not motion.within_bounds(traj, envelope):
            return "BoundsResidual", None, 0.0
        if planes is not None:
            margin = planes.margins(traj.positions)
            margin[planes.soft] += slack
            if margin.min() < -cfg.tolerance or np.any(slack < -cfg.tolerance):
                return "SupportResidual", None, 0.0
        return status, traj, float(slack.max(initial=0.0))
