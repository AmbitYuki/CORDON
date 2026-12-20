from dataclasses import replace

import numpy as np
import pytest

from cordon.control import ControlConfig, Controller, barrier_rows
from cordon.core import Entity, Obstacle


def body():
    return Entity("U0", "uav", np.array([0.0, 0.0, 1.5]), np.zeros(3), np.eye(3), np.eye(3))


def floor(x: float, name="B"):
    return Obstacle(name, "building", np.array([x, 0.0, 1.5]), np.zeros(3), np.zeros(3), np.eye(3))


def test_affine_row_matches_numerical_second_derivative():
    rng = np.random.default_rng(129)
    config = ControlConfig()
    for _ in range(16):
        m = rng.standard_normal((3, 3))
        ego = replace(body(), vel=rng.normal(size=3))
        obs = replace(
            floor(1.4), q=m @ m.T + 0.3 * np.eye(3), vel=rng.normal(size=3), acc=rng.normal(size=3)
        )
        rows = barrier_rows(ego, (obs,), config)
        u = rng.normal(size=3)

        def h(t):
            r = ego.pos - obs.pos + t * (ego.vel - obs.vel) + 0.5 * t**2 * (u - obs.acc)
            return np.sqrt(r @ np.linalg.solve(obs.q, r)) - 1

        dt = 1e-4
        h_dot = (h(dt) - h(-dt)) / (2 * dt)
        h_ddot = (h(dt) - 2 * h(0) + h(-dt)) / dt**2
        expected = (
            h_ddot + (config.alpha1 + config.alpha2) * h_dot + config.alpha1 * config.alpha2 * h(0)
        )
        assert rows.residuals(u)[0] == pytest.approx(expected, abs=2e-6)


def test_projection_only_changes_normal_component():
    result = Controller().filter(body(), np.array([2.0, 0.5, -0.1]), (floor(1.1),))
    assert result.feasible and result.constraints == 1
    np.testing.assert_allclose(result.u, [0.6, 0.5, -0.1], atol=2e-5)
    assert abs(result.min_residual) < 2e-5
    assert result.min_h == pytest.approx(0.1)
    assert result.min_psi == pytest.approx(0.2)
    assert result.limiting_id == "B"


def test_projection_on_ball_and_plane():
    result = Controller().filter(body(), np.array([5.0, 9.0, 0.0]), (floor(1.1),))
    assert result.feasible
    assert np.linalg.norm(result.u) <= 4.0 + 1e-9
    np.testing.assert_allclose(result.u, [0.6, np.sqrt(16.0 - 0.6**2), 0.0], atol=2e-5)


def test_filter_ignores_semantics_self_and_out_of_range():
    command = np.array([8.0, 0.0, 0.0])
    ego = body()
    obstacles = (
        floor(1.01, ego.id),
        floor(9.0),
        replace(floor(0.1), floor=False, hard=True, tier=3),
    )
    result = Controller().filter(ego, command, obstacles)
    assert result.feasible and result.constraints == 0
    np.testing.assert_allclose(result.u, [4.0, 0.0, 0.0])
    assert result.correction == pytest.approx(4.0)


def test_noninterference_under_arbitrary_semantic_expansion():
    control = Controller()
    ego = body()
    cmd = np.array([3.0, 0.0, 0.0])
    obstacles = (floor(1.3),)
    extras = tuple(
        replace(floor(0.2 + i / 9), q=(i + 4) ** 2 * np.eye(3), floor=False, hard=i % 2 == 1)
        for i in range(12)
    )
    expected = control.filter(ego, cmd, obstacles)
    actual = control.filter(ego, cmd, extras + obstacles)
    np.testing.assert_array_equal(actual.u, expected.u)
    assert actual.min_residual == expected.min_residual


def test_opposed_constraints_use_minimax_and_report_infeasibility():
    result = Controller().filter(
        body(), np.array([1.0, 2.0, 3.0]), (floor(0.8, "R"), floor(-0.8, "L"))
    )
    assert not result.feasible and result.status == "Minimax"
    assert result.min_residual == pytest.approx(-1.2, abs=2e-5)
    assert abs(result.u[0]) < 2e-5


def test_coincident_center_is_never_reported_feasible():
    result = Controller().filter(body(), np.zeros(3), (floor(0.0),))
    assert not result.feasible
    assert result.status == "DegenerateFloor"
    assert np.isfinite(result.u).all() and np.linalg.norm(result.u) <= 4.0 + 1e-9


def test_feasible_filter_does_not_imply_safe_initial_state():
    result = Controller().filter(body(), np.zeros(3), (floor(0.9),))
    assert result.feasible
    assert result.min_h < 0 and result.min_psi < 0


def test_bad_shape_and_nonfinite_commands_rejected():
    with pytest.raises(ValueError, match="positive definite"):
        Controller().filter(body(), np.zeros(3), (replace(floor(1.0), q=np.zeros((3, 3))),))
    with pytest.raises(ValueError):
        Controller().filter(body(), np.array([np.nan, 0.0, 0.0]), ())


def test_two_simultaneous_planes():
    right = floor(1.1, "R")
    front = replace(floor(1.2, "F"), pos=np.array([0.0, 1.2, 1.5]))
    command = np.array([3.0, 2.0, 1.0])
    result = Controller().filter(body(), command, (right, front))
    assert result.feasible
    np.testing.assert_allclose(result.u, [0.6, 1.2, 1.0], atol=2e-5)


def test_unattainable_single_half_space_has_saturated_solution():
    result = Controller().filter(body(), np.array([0.0, 1.0, 0.0]), (floor(0.2),))
    assert not result.feasible
    np.testing.assert_allclose(result.u, [-4.0, 0.0, 0.0], atol=2e-5)
    assert result.min_residual == pytest.approx(-0.8, abs=2e-5)
