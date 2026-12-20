from __future__ import annotations

from dataclasses import replace
from itertools import permutations
from math import exp

import numpy as np
import pytest
from numpy.testing import assert_allclose

from cordon.cognition import DirectiveSet, RuntimeConfig, issue
from cordon.cognition.detector import Incident, hedge_directive
from cordon.core import Entity, Event, Proposal, Reply, Scene, Token, Weighted
from cordon.geometry import (
    Compiler,
    FrozenWeighted,
    GeometryConfig,
    compile_matrix,
    floor_matrix,
)

TOKEN = Token("D1", 2, 1.3, "long", "heading", 1.0, "soft")
PROPOSAL = Proposal(TOKEN, tuple(float(i == 3) for i in range(21)))


def _scene(t=0.0, x=2.0, velocity=(0.0, 1.0, 0.0), sigma=0.04):
    ego = Entity(
        "U0", "uav", np.array([0.0, 0.0, 1.5]), np.zeros(3), np.eye(3) * 0.02, np.zeros((3, 3))
    )
    target = Entity(
        "D1",
        "intruder",
        np.array([x, 0.0, 1.5]),
        np.array(velocity),
        np.eye(3) * 0.04,
        np.eye(3) * sigma**2,
        vel_cov=np.eye(3) * 0.1**2,
    )
    return Scene(t, {"U0": ego, "D1": target}, {"U0": np.array([7.0, 0.0, 1.5])})


def _directives(scene, cfg, sequence=0):
    return issue(
        Reply((PROPOSAL,), speed_cap=0.8, alt_floor=1.2),
        scene,
        None,
        "deliberative",
        ("U0",),
        sequence,
        scene.time,
        cfg,
        lambda proposal, kind: proposal.token,
    )


def _compile(directives, scene, cfg):
    view = DirectiveSet().extend(directives).read(scene, cfg)["U0"]
    return Compiler().prepare(scene).compile("U0", view.buffers, check=False)


def test_hard_expiry_keeps_the_boundary_then_releases_all_fields():
    cfg = RuntimeConfig(authority_decay=False)
    state = DirectiveSet().extend(_directives(_scene(), cfg))
    view = state.read(_scene(t=1.0), cfg)["U0"]
    assert view.buffers[0].weight == 1.0
    assert view.speed_cap == pytest.approx(0.8) and view.alt_floor == pytest.approx(1.2)
    view = state.read(_scene(t=1.001), cfg)["U0"]
    assert view.buffers == (), "Expired directives must leave no active buffers"
    assert view.speed_cap == cfg.vmax and view.alt_floor == cfg.zlo
    assert not state.active(_scene(t=1.001), cfg).items
    smooth = replace(cfg, authority_decay=True)
    view = state.read(_scene(t=3.0), smooth)["U0"]
    assert view.buffers[0].weight == pytest.approx(exp(-1))
    assert view.speed_cap == pytest.approx(cfg.vmax + exp(-1) * (0.8 - cfg.vmax))
    assert view.alt_floor == pytest.approx(cfg.zlo + exp(-1) * (1.2 - cfg.zlo))


def test_absolute_snapshot_freezes_center_axes_and_extent_but_never_the_filter():
    frozen = RuntimeConfig(reanchor=False)
    live = replace(frozen, reanchor=True)
    before = _scene()
    prior = before.entities["D1"]
    expected = compile_matrix(prior, floor_matrix(prior, GeometryConfig()), TOKEN, GeometryConfig())
    absolute_directives = _directives(before, frozen)
    relative_directives = _directives(before, live)
    prior.pos[:] = 0
    prior.vel[:] = 0
    prior.extent[:] *= 4
    after = _scene(0.6, x=3.0, velocity=(1.0, 0.0, 0.0), sigma=0.2)
    absolute = _compile(absolute_directives, after, frozen)
    relative = _compile(relative_directives, after, live)
    for result in (absolute, relative):
        (current,) = result.filter_obstacles
        assert current is result.obstacles[0], "The filter must read the current physical floor"
        assert_allclose(current.pos, [3, 0, 1.5])
        assert_allclose(current.q, floor_matrix(after.entities["D1"], GeometryConfig()))
        assert current.future_q is not None
    frozen_extra, live_extra = absolute.obstacles[1], relative.obstacles[1]
    assert_allclose(frozen_extra.q, expected)
    assert_allclose(frozen_extra.pos, [2, 0, 1.5])
    assert_allclose(frozen_extra.vel, 0.0)
    assert frozen_extra.future_q is None
    assert_allclose(live_extra.pos, [3, 0, 1.5])
    assert_allclose(live_extra.vel, [1, 0, 0])
    assert live_extra.future_q is not None
    assert frozen_extra.q[1, 1] > frozen_extra.q[0, 0]
    assert live_extra.q[1, 1] < live_extra.q[0, 0]


def test_independent_absolute_centers_survive_deduplication_and_pruning():
    cfg = RuntimeConfig(reanchor=False)
    first, second = _scene(), _scene(0.2, x=3.0)
    commands = _directives(first, cfg)
    commands += _directives(second, cfg, sequence=1)
    current = _scene(0.4, x=4.0)
    result = _compile(commands + commands, current, cfg)
    assert [item.pos[0] for item in result.obstacles] == [4.0, 2.0, 3.0]
    active = DirectiveSet().extend(commands).read(current, cfg)["U0"]
    assert all(isinstance(item, FrozenWeighted) for item in active.buffers)
    p = Compiler().prepare(current)
    for records in permutations((*active.buffers, Weighted(TOKEN))):
        output = p.compile("U0", records, check=False)
        assert [item.pos[0] for item in output.obstacles] == [4.0, 4.0, 2.0, 3.0]


def test_hedge_snapshot_still_checks_structural_guard():
    cfg = RuntimeConfig(reanchor=False)
    incident = Incident(2, Event("closing", "U0", "D1", 1.0), 0.0, 0.0)
    command = hedge_directive(incident, _scene(), cfg)
    after = _scene(0.4, x=2.5)
    compiled = _compile([command], after, cfg)
    assert compiled.obstacles[1].pos[0] == 2.0
    assert compiled.filter_obstacles[0].pos[0] == 2.5
    after.entities["D1"] = replace(after.entities["D1"], kind="ground")
    assert not DirectiveSet().extend([command]).active(after, cfg).items
    del after.entities["D1"]
    assert not DirectiveSet().extend([command]).active(after, cfg).items


def test_raw_language_uses_extent_and_profile_without_majorisation_or_floor_clip():
    cfg = GeometryConfig(dominance=False)
    scene = _scene()
    e = scene.entities["D1"]
    q = floor_matrix(e, cfg)
    token = replace(TOKEN, shape="flat", mag=1.0)
    expected = np.diag([0.04, 0.04, 0.04 * 0.6**2])
    raw = compile_matrix(e, q, token, cfg)
    assert_allclose(raw, expected)
    assert np.linalg.eigvalsh(raw - q)[0] < 0
    assert_allclose(compile_matrix(e, q, token, replace(cfg, dominance=True)), q)
    result = Compiler(cfg).prepare(scene).compile("U0", (Weighted(token),), check=False)
    (constraint,) = result.obstacles
    assert not constraint.floor and not constraint.hard and constraint.future_q is None
    assert_allclose(constraint.q, expected)
    (floor,) = result.filter_obstacles
    assert floor.hard and floor.floor and floor.future_q is not None
    assert_allclose(floor.q, q)


def test_raw_rotated_frame_uses_diagonal_and_preserves_age_interpolation():
    cfg = GeometryConfig(dominance=False)
    scene = _scene(velocity=(1.0, 1.0, 0.0))
    target = replace(scene.entities["D1"], extent=np.diag([0.09, 0.01, 0.04]))
    scene.entities["D1"] = target
    r = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, np.sqrt(2.0)]]) / np.sqrt(2.0)
    mu = np.array([1.6, 1.0, 1.0]) * TOKEN.mag
    expected = r @ np.diag(np.diag(r.T @ target.extent @ r) * mu**2) @ r.T
    view = Compiler(cfg).prepare(scene).compile("U0", (Weighted(TOKEN, 0.3),), check=False)
    assert_allclose(
        view.obstacles[0].q, target.extent + 0.3 * (expected - target.extent), atol=1e-14
    )


def test_raw_mode_preserves_unmentioned_floors_gates_and_nonphysical_virtuals():
    cfg = GeometryConfig(dominance=False)
    scene = _scene()
    target = scene.entities["D1"]
    scene.entities["D2"] = replace(target, id="D2")
    scene.entities["G"] = replace(target, id="G", kind="gate", aperture=1.6)
    virtual = replace(target, id="V")
    p = Compiler(cfg).prepare(scene, virtuals=[virtual])
    records = (
        Weighted(replace(TOKEN, mag=1.0, shape="iso")),
        Weighted(replace(TOKEN, id="D2"), 0.0),
        Weighted(replace(TOKEN, id="G")),
        Weighted(replace(TOKEN, id="absent")),
    )
    result = p.compile("U0", records, check=False)
    assert {o.id for o in result.filter_obstacles if o.kind != "gate"} == {"D1", "D2"}
    assert sum(o.kind == "gate" for o in result.filter_obstacles) == cfg.beads
    assert all(o.floor for o in result.filter_obstacles)
    assert sum(o.kind == "gate" and o.floor for o in result.obstacles) == cfg.beads
    assert {o.id for o in result.obstacles if not o.floor} == {"D1", "V"}
    assert {o.id for o in result.obstacles if o.floor and o.kind != "gate"} == {"D2"}


@pytest.mark.parametrize("name", ["dominance", "reanchor", "authority_decay"])
def test_ablation_flags_reject_string_values(name):
    constructor = GeometryConfig if name == "dominance" else RuntimeConfig
    with pytest.raises(ValueError):
        constructor(**{name: "false"})
