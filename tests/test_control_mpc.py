from dataclasses import replace

import numpy as np
import pytest

from cordon.control import ControlConfig, Controller
from cordon.control.kinematics import Kinematics
from cordon.control.program import HorizonProgram
from cordon.control.support import predict
from cordon.core import Entity, Obstacle


def start():
    return Entity("U0", "uav", np.array([0.0, 0.0, 1.5]), np.zeros(3), np.eye(3), np.eye(3))


def sphere(x: float, radius: float):
    return Obstacle(
        "S", "building", np.array([x, 0.0, 1.5]), np.zeros(3), np.zeros(3), radius**2 * np.eye(3)
    )


def goal():
    return np.array([5.0, 0.0, 1.5])


def test_condensed_free_solution_agrees_with_sparse_program():
    c = ControlConfig(horizon=12)
    motion = Kinematics(c)
    ego = start()
    ref, vel = motion.reference(ego, np.array([0.2, 0.2, 1.5]), 1.9)
    envelope = motion.envelope(ego, 1.9, 0.35)
    free = motion.free(ego, ref, vel)
    assert motion.within_bounds(free, envelope)
    status, traj, slack = HorizonProgram(motion).run(ego, ref, vel, envelope, None)
    assert status == "Solved" and traj is not None and slack == 0.0
    np.testing.assert_allclose(traj.controls, free.controls, atol=1e-5)
    np.testing.assert_allclose(traj.positions, free.positions, atol=1e-5)


def test_dynamic_obstacle_future_matrices_and_tangent_support():
    c = ControlConfig(horizon=12)
    ego = start()
    motion = Kinematics(c)
    q = np.diag([0.5, 0.25, 1.0])
    ob = replace(
        sphere(2.0, 0.2),
        vel=np.array([-0.4, 0.0, 0.0]),
        future_q=(motion.times[:, None, None] + 1) * q,
    )
    pairs = predict(ego, (ob,), motion.times, motion.envelope(ego, 2.0, 0.35), c)
    assert pairs is not None
    assert pairs.stages[-1] == 11
    np.testing.assert_allclose(pairs.centers[-1], [2.0 - 0.4 * 1.2, 0.0, 1.5])
    np.testing.assert_allclose(pairs.q[-1], 2.2 * q)
    ref, _ = motion.reference(ego, np.array([3.0, 0.6, 1.4]), 2.0)
    planes = pairs.supports(ref, ego.pos)
    relative = ref[pairs.stages] - pairs.centers
    tangent = pairs.centers + relative / np.sqrt(pairs.distance2(ref))[:, None]
    np.testing.assert_allclose(np.einsum("ij,ij->i", planes.normals, tangent), planes.rhs)


def test_discrete_dynamics_input_speed_and_hard_exterior():
    c = ControlConfig()
    obs = sphere(2.0, 0.8)
    ego = start()
    result = Controller(c).plan(ego, goal(), (obs,), 1.8, 0.35)
    assert result.feasible and result.strict_feasible
    assert result.max_slack == 0
    assert np.linalg.norm(result.u) <= c.amax + c.tolerance
    pos, vel = ego.pos, ego.vel
    for k, u in enumerate(result.controls):
        assert np.linalg.norm(u) <= c.amax + c.tolerance
        pos = pos + c.step * vel + 0.5 * c.step**2 * u
        vel = vel + c.step * u
        assert np.linalg.norm(vel) <= 1.8 + c.tolerance
        np.testing.assert_allclose(pos, result.positions[k], atol=1e-8)
        np.testing.assert_allclose(vel, result.velocities[k], atol=1e-8)
        assert np.linalg.norm(pos - obs.pos) >= 0.8 - c.tolerance


def test_tier_penalties_and_hard_floor():
    c = ControlConfig(horizon=8)
    obstacle = sphere(1.1, 1.4)
    results = [
        Controller(c).plan(
            start(), goal(), (replace(obstacle, hard=False, floor=False, tier=i),), 2.0, 0.35
        )
        for i in (0, 3)
    ]
    assert all(r.feasible for r in results)
    assert 0.0 < results[1].max_slack < results[0].max_slack
    for o in (obstacle, replace(obstacle, hard=False), replace(obstacle, floor=False)):
        result = Controller(c).plan(start(), goal(), (o,), 2.0, 0.35)
        assert not result.feasible
        assert result.max_slack == 0.0 and np.isfinite(result.u).all()


def test_recovery_envelope_reports_original_violation():
    cfg = ControlConfig()
    ctrl = Controller(cfg)
    ego = replace(start(), vel=np.array([2.0, 0.0, 0.0]))
    result = ctrl.plan(ego, goal(), (), 0.4, 0.35)
    assert result.feasible and not result.strict_feasible
    assert result.speed_recovery and result.u[0] < -3.2
    assert np.linalg.norm(result.velocities[-1]) <= 0.4 + cfg.tolerance
    result = ctrl.plan(start(), goal(), (), 1.6, 2.1)
    assert result.feasible and not result.strict_feasible
    assert result.altitude_recovery
    assert result.positions[-1, 2] >= 2.1 - cfg.tolerance


def test_closed_loop_around_sphere():
    cfg = ControlConfig(horizon=12)
    controller = Controller(cfg)
    ego = start()
    obstacle = sphere(2.25, 0.75)
    for _ in range(120):
        plan = controller.plan(ego, goal(), (obstacle,), 2.0, 0.35)
        result = controller.filter(ego, plan.u, (obstacle,))
        assert result.feasible
        dt = cfg.dt
        ego = replace(
            ego, pos=ego.pos + dt * ego.vel + 0.5 * dt**2 * result.u, vel=ego.vel + dt * result.u
        )
        assert np.linalg.norm(ego.pos - obstacle.pos) >= 0.75
        if np.linalg.norm(ego.pos - goal()) < 0.15:
            break
    assert np.linalg.norm(ego.pos - goal()) < 0.15


def test_cache_reset_and_non_aliasing():
    ctrl = Controller()
    ob = sphere(2.0, 0.7)
    plan = ctrl.plan(start(), goal(), (ob,), 2.0, 0.35)
    expected = plan.u.copy()
    plan.controls[:] = np.nan
    assert ctrl.plan(start(), goal(), (ob,), 2.0, 0.35).feasible
    ctrl.reset()
    np.testing.assert_allclose(ctrl.plan(start(), goal(), (ob,), 2.0, 0.35).u, expected)


@pytest.mark.parametrize(
    "params",
    [
        {"horizon": 0},
        {"step": 0.0},
        {"vmax": float("nan")},
        {"alpha2": -1.0},
        {"tier_costs": (1.0, 2.0, 2.0, 4.0)},
    ],
)
def test_reject_invalid_configuration(params):
    with pytest.raises(ValueError):
        ControlConfig(**params)


def test_unsupported_altitude_does_not_replace_flight_envelope():
    c = Controller()
    result = c.plan(start(), goal(), (), 1.8, 10.0)
    assert not result.feasible and result.status == "AltitudeConflict"
    assert np.max(result.positions[:, 2]) <= c.config.zhi
