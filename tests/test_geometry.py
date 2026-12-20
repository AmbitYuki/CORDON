from __future__ import annotations

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import chi2

from cordon.core import Entity, Obstacle, Scene, Token, Weighted
from cordon.geometry import (
    Compiler,
    GeometryConfig,
    VoxelGraph,
    cap_matrix,
    compile_matrix,
    floor_matrix,
    gate_centers,
    minkowski_outer,
)


def entity(name="D2", kind="intruder", pos=(3.0, 0.0, 1.5), radius=0.2):
    return Entity(name, kind, np.array(pos), np.zeros(3), np.eye(3) * radius**2, np.zeros((3, 3)))


def scene(*objects):
    ego = entity("U0", "uav", (0.0, 0.0, 1.5), 0.14)
    objects = (ego, *objects)
    return Scene(0.0, {e.id: e for e in objects}, {"U0": np.array([6.0, 0.0, 1.5])})


def token(name="D2", mag=1.7, tier=2, mode="soft"):
    return Token(name, tier, mag, "iso", "body", 2.0, mode)


def test_minkowski_support_upper_bound_and_degenerate_summand():
    rng = np.random.default_rng(911)
    a, b = rng.standard_normal((2, 3, 3))
    a, b = a.T @ a, b.T @ b
    m = minkowski_outer(a, b)
    directions = rng.standard_normal((300, 3))

    def support(q):
        return np.sqrt(np.einsum("ni,ij,nj->n", directions, q, directions))

    assert np.all(support(m) + 1e-12 >= support(a) + support(b))
    assert_allclose(minkowski_outer(a, np.zeros_like(a)), a)
    assert_allclose(minkowski_outer(np.zeros_like(a), b), b)
    assert_allclose(np.trace(m), (np.sqrt(a.trace()) + np.sqrt(b.trace())) ** 2)


def test_spherical_floor_has_exact_radius_including_prediction_noise():
    eye = np.eye(3)
    e = replace(
        entity(),
        cov=0.05**2 * eye,
        vel_cov=0.1**2 * eye,
        acc_cov=0.02**2 * eye,
    )
    cfg = GeometryConfig()
    h = 1.25
    var = 0.05**2 + h**2 * 0.1**2 + h * 0.02**2
    radius = 0.2 + np.sqrt(chi2.ppf(0.95, 3) * var) + cfg.radius + cfg.tracking
    assert_allclose(floor_matrix(e, cfg, h), radius**2 * eye)
    with pytest.raises(ValueError):
        floor_matrix(e, cfg, -0.01)


@pytest.mark.parametrize("shape", ["iso", "long", "wide", "flat"])
@pytest.mark.parametrize("frame", ["body", "heading"])
def test_floor_sandwich_for_anisotropic_directions_and_caps(shape, frame):
    rng = np.random.default_rng(81)
    cfg = GeometryConfig(class_caps={"intruder": 2.6})
    for mag in (-1, 0.4, 1.0, 1.7, 3.6, np.inf):
        r = rng.normal(size=(3, 3))
        q = r @ r.T + 0.02 * np.eye(3)
        e = replace(entity(), vel=rng.normal(size=3))
        t = replace(token(mag=mag), frame=frame, shape=shape)
        compiled = compile_matrix(e, q, t, cfg)
        cap = cap_matrix(q, 2.6)
        assert np.isfinite(compiled).all()
        assert np.linalg.eigvalsh(compiled - q).min() >= -1e-10
        assert np.linalg.eigvalsh(cap - compiled).min() >= -1e-10


def test_worked_example_rotation_and_magnitude_saturation():
    e = replace(entity(), vel=np.array([0.0, -2.0, 0.2]))
    t = replace(token(mag=1.9 * 1.19), frame="heading", shape="long")
    q = compile_matrix(e, np.eye(3), t, GeometryConfig())
    assert_allclose(q, np.diag(np.square([2.261, 3.0, 2.261])))
    q = compile_matrix(entity(), np.eye(3), t, GeometryConfig())
    assert_allclose(q, np.diag(np.square([3.0, 2.261, 2.261])))


def test_decay_interpolates_matrices_at_each_stage():
    cfg = GeometryConfig(horizon=5, class_caps={"intruder": 2.2})
    e = replace(entity(), vel_cov=np.eye(3) * 0.01)
    p = Compiler(cfg).prepare(scene(e))
    floor, extra = p.compile("U0", (Weighted(token(mag=np.inf), 0.25),), check=False).obstacles
    scale = 1 + 0.25 * (2.2**2 - 1)
    assert_allclose(extra.q, scale * floor.q)
    assert extra.future_q.shape == (5, 3, 3)
    assert_allclose(extra.future_q, scale * floor.future_q)
    assert_allclose(floor.future_q[4], floor_matrix(e, cfg, 0.5))


def test_gate_rim_is_covered_but_center_stays_open_for_all_tokens():
    e = replace(
        entity("G1", "gate"),
        aperture=1.6,
        normal=np.array([0.8, 0.6, 0.0]),
        cov=np.eye(3) * 0.05**2,
    )
    cfg = GeometryConfig()
    centers = gate_centers(e, cfg)
    assert_allclose((centers - e.pos) @ e.normal, 0.0, atol=1e-12)
    assert_allclose(np.linalg.norm(centers - e.pos, axis=1), 0.865)
    result = (
        Compiler(cfg)
        .prepare(scene(e))
        .compile("U0", (Weighted(token("G1", mag=1000, mode="hard")),))
    )
    assert len(result.obstacles) == cfg.beads
    assert all(o.kind == "gate" and o.floor and o.hard for o in result.obstacles)
    bead_radius = np.sqrt(result.obstacles[0].q[0, 0])
    assert bead_radius < 0.865
    angles = np.linspace(0.0, 2 * np.pi, 721)[:, None]
    ring = e.pos + 0.865 * (
        np.sin(angles) * np.array([-0.6, 0.8, 0.0]) + np.cos(angles) * np.array([0.0, 0.0, 1.0])
    )
    nearest = np.linalg.norm(ring[:, None] - centers, axis=2).min(axis=1)
    assert (nearest + cfg.tube + cfg.radius + cfg.tracking <= bead_radius).all()


def test_union_pruning_keeps_hard_inside_soft_and_permutation_invariance():
    p = Compiler().prepare(scene(entity()))
    large_soft = Weighted(token(mag=1.9))
    small_hard = Weighted(token(mag=1.5, mode="hard"))
    dominated = Weighted(token(mag=1.3))
    for records in permutations([large_soft, small_hard, dominated]):
        result = p.compile("U0", records + (large_soft,), check=False)
        floor, hard, soft = result.obstacles
        assert floor.floor and hard.hard and not soft.hard
        assert_allclose(hard.q, 1.5**2 * floor.q)
        assert_allclose(soft.q, 1.9**2 * floor.q)


def test_pruning_compares_all_predictions_not_just_current_q():
    e = replace(entity(), vel=np.array([1.0, 0.0, 0.0]), vel_cov=np.diag([0.001, 0.002, 1.0]))
    p = Compiler().prepare(scene(e))
    a = Weighted(replace(token(mag=1.5), shape="long", frame="heading"))
    b = Weighted(replace(token(mag=1.6), shape="long", frame="body"))
    _, first, second = p.compile("U0", (a, b), check=False).obstacles
    assert np.linalg.eigvalsh(first.q - second.q).min() > 0.0
    assert np.linalg.eigvalsh(first.future_q - second.future_q).min() < 0.0


def test_ignores_missing_self_and_invalid_records_without_removing_physical_objects():
    p = Compiler().prepare(scene(entity(), entity("U1", "uav")))
    records = (
        Weighted(token("D99")),
        Weighted(token("U0")),
        Weighted(token(), 0),
        Weighted(replace(token(), frame="unknown")),
        Weighted(token(mag=np.nan)),
        Weighted(token(mag=1.0)),
    )
    result = p.compile("U0", records, check=False)
    assert [o.id for o in result.obstacles] == ["D2", "U1"]
    assert all(o.floor for o in result.obstacles)


def test_ladder_first_feasible_step_and_cache_reanchoring():
    e = entity(pos=(-0.64, 0.0, 1.5))
    comp = Compiler()
    records = (Weighted(token(mag=2.0)),)
    first = comp.prepare(scene(e)).compile("U0", records)
    assert first.checked and not first.no_go
    assert first.reductions == 4
    floor, soft = first.obstacles
    assert_allclose(soft.q, 1.6**2 * floor.q)
    moved = replace(e, pos=np.array([-2.0, 0.0, 1.5]))
    cached = comp.prepare(scene(moved)).compile("U0", records, check=False)
    assert not cached.checked and cached.reductions == 4
    assert_allclose(cached.obstacles[-1].q, soft.q)
    assert_allclose(cached.obstacles[-1].pos, moved.pos)
    comp.reset()
    reset = comp.prepare(scene(moved)).compile("U0", records, check=False)
    assert reset.reductions == 0


def test_ladder_respects_tier_order_and_never_relaxes_hard_constraints():
    near = entity(pos=(-0.64, 0.0, 1.5))
    far = entity("B", "building", pos=(2.5, 1.5, 1.5))
    p = Compiler().prepare(scene(near, far))
    records = (Weighted(token(mag=2.0, tier=3)), Weighted(token("B", mag=1.3, tier=0)))
    result = p.compile("U0", records)
    assert result.reductions == 7
    assert not result.no_go
    assert [o.id for o in result.obstacles if not o.floor] == ["D2"]
    result = p.compile("U0", (Weighted(token(mag=2.0, mode="hard")),))
    assert result.no_go and result.reductions == 0
    assert len(result.obstacles) == 3
    assert all(o.hard for o in result.obstacles)


def test_forbidden_initial_state_requests_hold_even_with_empty_semantics():
    near = entity(pos=(-0.1, 0.0, 1.5))
    result = Compiler().prepare(scene(near)).compile("U0", ())
    assert result.no_go and result.obstacles[0].floor
    assert result.reductions == 0


def test_virtuals_are_limited_and_excluded_from_filter_floors():
    known = entity()
    unknown = entity("V0", "gust")
    p = Compiler(GeometryConfig(max_virtuals=1)).prepare(
        scene(known), [known, unknown, entity("V1")]
    )
    floor, virtual = p.compile("U0", (), check=False).obstacles
    assert floor.floor and floor.id == "D2"
    assert not virtual.floor and virtual.hard and virtual.id == "V0"


def test_grid_can_wait_for_a_moving_wall_but_a_static_cut_blocks_the_way():
    cfg = GeometryConfig(spacing=0.25, margin=1.0, zlo=1.0, zhi=2.0)
    start, goal = np.array([0.0, 0.0, 1.5]), np.array([6.0, 0.0, 1.5])
    wall = Obstacle(
        "W", "ground", np.array([3.0, 0.0, 1.5]), np.zeros(3), np.zeros(3), np.diag([0.6, 9, 9])
    )
    assert not VoxelGraph(start, goal, [wall], cfg).reachable([])
    moving = replace(wall, vel=np.array([0.0, 3.0, 0.0]))
    assert VoxelGraph(start, goal, [moving], cfg).reachable([])


@pytest.mark.parametrize(
    "bad",
    [
        {"confidence": 1.0},
        {"cap": 0.8},
        {"class_caps": {"unknown": 3.0}},
        {"class_caps": {"intruder": np.nan}},
        {"decrement": 0.0},
        {"beads": 3},
        {"horizon": 0},
        {"slices": 1},
        {"radius": -0.1},
    ],
)
def test_configuration_rejects_unsafe_or_degenerate_inputs(bad):
    with pytest.raises(ValueError):
        GeometryConfig(**bad)


def test_bad_physical_extent_is_not_silently_discarded():
    invalid = replace(entity(), extent=np.diag([0.1, 1.0, -0.1]))
    with pytest.raises(ValueError):
        Compiler().prepare(scene(invalid))


def test_voxel_broadphase_agrees_with_dense_quadratic_forms():
    cfg = GeometryConfig(spacing=0.27, margin=0.8, horizon=8, slices=4)
    start, goal = np.array([0.0, 0.0, 1.5]), np.array([3.8, 0.0, 1.5])
    rng = np.random.default_rng(767)
    obstacles = []
    for i in range(4):
        a = rng.normal(size=(3, 3)) * 0.35
        q = a.T @ a + 0.06 * np.eye(3)
        obstacles.append(
            Obstacle(
                f"E{i}",
                "ground",
                np.array([0.8 * i, 0.1, 1.7]),
                rng.normal(size=3),
                np.zeros(3),
                q,
                future_q=np.linspace(1.05, 1.4, cfg.horizon)[:, None, None] * q,
            )
        )
    graph = VoxelGraph(start, goal, obstacles, cfg)
    points = np.stack(np.meshgrid(*graph.axes, indexing="ij"), axis=-1)
    for t, step, actual in zip(graph.times, graph.indices, graph.fixed):
        dense = np.zeros(graph.shape, dtype=bool)
        for o in obstacles:
            delta = points - o.pos - t * o.vel
            w = np.linalg.inv(o.q if step == 0 else o.future_q[step - 1])
            dense |= np.einsum("...i,ij,...j->...", delta, w, delta) < 1.0
        np.testing.assert_array_equal(dense, actual)


def test_vectorized_floor_keeps_peer_radius_and_excludes_observer():
    a = entity("U1", "uav", radius=0.14)
    cfg = GeometryConfig()
    p = Compiler(cfg).prepare(scene(a))
    (first,) = p.compile("U0", (), check=False).obstacles
    (second,) = p.compile("U1", (), check=False).obstacles
    assert (first.id, second.id) == ("U1", "U0")
    assert_allclose(first.q, (2 * cfg.radius + cfg.tracking) ** 2 * np.eye(3))
    assert_allclose(second.q, first.q)
