from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from cordon.core import Entity, Scene
from cordon.simulation import SCENARIOS, World, WorldConfig
from cordon.simulation.contacts import segment_ellipsoid_distance
from cordon.simulation.dynamics import EstimationError
from cordon.simulation.scenarios import Track

QUIET = WorldConfig(
    dt=1.0,
    position_noise=0.0,
    velocity_noise=0.0,
    acceleration_noise=0.0,
    wind_std=0.0,
    thrust_lag=0.0,
    vmax=10.0,
)


def body(key, kind, pos, vel=(0, 0, 0), axes=(0.14, 0.14, 0.14), **kwargs):
    return Entity(
        key,
        kind,
        np.array(pos, float),
        np.array(vel, float),
        np.diag(np.square(axes)),
        np.eye(3) * 0.0025,
        **kwargs,
    )


def mission(objects, goals=None, config=QUIET):
    entities = {e.id: e for e in objects}
    if goals is None:
        goals = {e.id: np.array([1.0, 0.0, 1.5]) for e in objects if e.kind == "uav"}
    return World.from_scene(Scene(0.0, entities, goals), seed=42, config=config)


def idle(world):
    world.step({uid: np.zeros(3) for uid in world.ids})


@pytest.mark.parametrize("sid", list(SCENARIOS))
def test_scenario_randomization(sid):
    spec = SCENARIOS[sid]
    for seed in range(8):
        world = World(sid, seed)
        s = world.truth()
        assert not world.collision
        assert world.time == 0
        counts = Counter(e.kind for e in s.entities.values())
        assert counts["uav"] == spec.fleet == len(s.goals)
        assert spec.buildings[0] <= counts["building"] <= spec.buildings[1]
        assert spec.ground[0] <= counts["ground"] <= spec.ground[1]
        assert counts["intruder"] == spec.intruders
        assert counts["gate"] == spec.gates
        assert spec.gusts[0] <= counts["gust"] <= spec.gusts[1]
        assert 18 <= world.direct_length / spec.fleet <= 24
        for e in s.entities.values():
            assert np.linalg.eigvalsh(e.extent).min() > 0
            if e.kind == "gate":
                assert 1.6 <= e.aperture <= 2.2
                assert e.normal[0] > 0
                assert np.linalg.norm(e.normal) == pytest.approx(1)
            if e.kind == "gust":
                assert 2 <= np.linalg.norm(e.gust) <= 4
            if e.kind == "intruder":
                assert 1.2 <= np.linalg.norm(e.vel) <= 2.2
                assert -e.vel[0] >= abs(e.vel[1])
            if e.kind == "ground":
                assert 0.8 <= np.linalg.norm(e.vel) <= 2
            if spec.gates and e.kind in {"building", "gust"}:
                assert abs(e.pos[1]) > 3 and e.pos[0] > 4


def test_scale_and_seed_repeatability():
    a, b = World("S6", 13, n=24), World("S6", 13, n=24)
    assert len(a.ids) == 24
    assert a.ids == b.ids
    static = a.observe().entities["G1"].pos.copy()
    assert not np.array_equal(a.truth().entities["G1"].pos, static)
    for _ in range(10):
        assert a.observe() is a.observe()
        idle(a)
        idle(b)
    for key, obj in a.observe().entities.items():
        assert_array_equal(obj.pos, b.observe().entities[key].pos)
        assert_array_equal(a.truth().entities[key].vel, b.truth().entities[key].vel)
    assert_array_equal(static, a.observe().entities["G1"].pos)
    assert a.time == 0.5
    assert a.min_clearance == b.min_clearance


def test_sensor_distribution_and_temporal_consistency():
    cfg = WorldConfig()
    err = EstimationError(np.random.default_rng(8), 12000, cfg)
    position, velocity = err.read()
    err.advance()
    next_position, next_velocity = err.read()
    assert np.std(next_position) == pytest.approx(cfg.position_noise, rel=0.02)
    assert np.std(next_velocity) == pytest.approx(cfg.velocity_noise, rel=0.02)
    assert np.std((next_position - position) / cfg.dt - velocity) < 0.05


def test_bad_input_does_not_advance_random_streams():
    w, ref = World("S3", 41), World("S3", 41)
    with pytest.raises(ValueError):
        w.step({})
    with pytest.raises(ValueError):
        w.step({k: np.full(3, np.nan) for k in w.ids})
    assert w.ticks == 0
    idle(w)
    idle(ref)
    assert_array_equal(w.observe().entities["U0"].pos, ref.observe().entities["U0"].pos)


def test_piecewise_motion_is_continuous():
    tr = Track(np.ones(3), np.array([1.0, 0.0, 0.0]), 1.5, np.array([0.0, 1.0, 0.0]))
    assert_allclose(tr.at(1.5)[0], tr.at(1.5 - 1.0e-8)[0], atol=1.0e-7)
    assert_allclose(tr.at(2)[0], [2.5, 1.5, 1.0])
    assert_allclose(tr.at(2)[1], [0.0, 1.0, 0.0])


def test_zero_order_hold_with_acceleration_and_speed_saturation():
    w = mission([body("U0", "uav", (0, 0, 1.5))], config=replace(QUIET, vmax=5))
    w.step({"U0": np.array([8.0, 0.0, 0.0])})
    assert_allclose(w.truth().entities["U0"].pos, [2.0, 0.0, 1.5])
    assert_allclose(w.truth().entities["U0"].vel, [4.0, 0.0, 0.0])
    w.step({"U0": np.array([8.0, 0.0, 0.0])})
    assert_allclose(w.truth().entities["U0"].vel, [5.0, 0.0, 0.0])
    assert w.path_length == pytest.approx(6.5)


def test_exact_thrust_lag():
    lag = 0.25
    w = mission([body("U0", "uav", (0, 0, 1.5))], config=replace(QUIET, thrust_lag=lag))
    w.step({"U0": np.array([1.0, 0.0, 0.0])})
    fraction = 1 - np.exp(-1 / lag)
    truth = w.truth().entities["U0"]
    assert truth.acc[0] == pytest.approx(fraction)
    assert truth.vel[0] == pytest.approx(1 - lag * fraction)
    assert truth.pos[0] == pytest.approx(0.5 - lag * (1 - lag * fraction))


def test_gust_applies_lateral_acceleration_without_collision():
    zone = body("W1", "gust", (0, 0, 1.5), axes=(1, 1, 1), gust=np.array([0.0, 3.0, 0.0]))
    w = mission([body("U0", "uav", (0, 0, 1.5)), zone])
    assert ("U0", "inside", "W1") in w.observe().relations
    idle(w)
    assert_allclose(w.truth().entities["U0"].vel, [0.0, 3.0, 0.0])
    assert ("U0", "inside", "W1") not in w.observe().relations
    idle(w)
    assert_allclose(w.truth().entities["U0"].vel, [0.0, 3.0, 0.0])
    assert not w.collision


def test_continuous_peer_and_intruder_clearance():
    for second in ("uav", "intruder"):
        w = mission(
            [
                body("U0", "uav", (-1, 0, 1.5), (2, 0, 0)),
                body("U1", second, (1, 0, 1.5), (-2, 0, 0)),
            ]
        )
        assert not w.collision
        idle(w)
        assert w.collision
        assert w.min_clearance == 0.0
        assert w.min_signed_clearance < 0
        idle(w)
        assert w.collision
        assert w.clearance > 0
        assert not w.success


@pytest.mark.parametrize(
    "offset,margin,passed", [(0, 0.86, True), (0.89, 0, False), (2.0, 0.73, False)]
)
def test_ring_is_not_a_filled_disc(offset, margin, passed):
    w = mission(
        [
            body("U0", "uav", (-1, offset, 1.5), (2, 0, 0)),
            body("G1", "gate", (0, 0, 1.5), aperture=2.0),
        ],
        {"U0": np.array([1.0, offset, 1.5])},
    )
    assert ("U0", "passes-through", "G1") in w.observe().relations
    idle(w)
    assert ("G1" in w.passed["U0"]) == passed
    assert w.collision == (margin == 0)
    assert w.success == passed
    assert w.min_clearance == pytest.approx(margin)
    assert (("U0", "passes-through", "G1") in w.observe().relations) != passed


def test_reverse_crossing_and_out_of_order_crossing_do_not_count():
    gates = [
        body("G1", "gate", (0, 0, 1.5), aperture=2.0),
        body("G2", "gate", (2, 0, 1.5), aperture=2.0),
    ]
    for pos, vel in [(1.0, -2.0), (1.0, 2.0)]:
        w = mission([body("U0", "uav", (pos, 0, 1.5), (vel, 0, 0)), *gates])
        idle(w)
        assert not w.collision
        assert not w.passed["U0"]
    w = mission([body("U0", "uav", (-1, 0, 1.5), (4, 0, 0)), *reversed(gates)])
    idle(w)
    assert w.passed["U0"] == {"G1", "G2"}


def test_conflicts_are_counted_per_contiguous_occupation():
    w = mission(
        [
            body("U0", "uav", (-0.2, -0.4, 1.5), (0.1, 0, 0)),
            body("U1", "uav", (-0.2, 0.4, 1.5), (0.1, 0, 0)),
            body("G1", "gate", (0, 0, 1.5), aperture=2.0),
        ]
    )
    for _ in range(6):
        idle(w)
    assert w.gate_conflicts == 1
    assert not w.collision


def test_euclidean_distance_off_axis_and_along_tangent():
    squared = np.array([4.0, 1.0, 0.25])
    normal = np.array([0.2, 0.7, -0.4])
    normal /= np.linalg.norm(normal)
    foot = squared * normal / np.sqrt(normal @ (squared * normal))
    tangent = np.cross(normal, np.array([0.2, 1.0, 0.5]))
    point = foot + 0.7 * normal
    assert segment_ellipsoid_distance(point, np.zeros(3), squared) == pytest.approx(0.7)
    assert segment_ellipsoid_distance(point - tangent, 2 * tangent, squared) == pytest.approx(0.7)


def test_initial_collision_is_not_lost():
    w = mission([body("U0", "uav", (0, 0, 1.5), (3, 0, 0)), body("S1", "building", (0, 0, 1.5))])
    assert w.collision
    idle(w)
    idle(w)
    assert w.min_clearance == 0.0
    assert w.clearance > 0.0


@pytest.mark.parametrize(
    "kw", [{"dt": 0}, {"thrust_lag": -1}, {"wind_shared": 1.2}, {"vmax": np.inf}]
)
def test_invalid_configuration(kw):
    with pytest.raises(ValueError):
        WorldConfig(**kw)


def test_invalid_scenario_and_scene():
    with pytest.raises(ValueError):
        World("S9", 0)
    with pytest.raises(ValueError):
        World("S2", 0, n=0)
    with pytest.raises(ValueError):
        World.from_scene(Scene(0.0, {}, {}))
    with pytest.raises(ValueError):
        mission([body("U0", "uav", (0, 0, 1.5)), body("G1", "gate", (1, 0, 1.5), aperture=-1.0)])
