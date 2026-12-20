from __future__ import annotations

from dataclasses import replace
from itertools import permutations
import json
from math import exp
from random import Random

import numpy as np
import pytest

from cordon.cognition import (
    PROFILES,
    Anchor,
    Detector,
    Directive,
    DirectiveSet,
    EarliestDeadlineFirst,
    Job,
    Runtime,
    RuntimeConfig,
    acyclic_order,
    deadline,
    dispatch,
    hedge_values,
    issue,
)
from cordon.cognition.faults import outage_windows
from cordon.cognition.profiles import estimate
from cordon.core import Entity, Event, Proposal, Reply, Scene, Token
from cordon.language import SurrogateBackend

CFG = RuntimeConfig(jitter=False)
HAZARD = Event("closing", "U0", "D2", 1.2)
TOKEN = Token("D2", 3, 1.7, "long", "heading", 1.0, "soft")


def _entity(key, kind, x=0.0, y=0.0):
    return Entity(
        key, kind, np.array([x, y, 1.5]), np.zeros(3), 0.04 * np.eye(3), 0.0025 * np.eye(3)
    )


def _scene(t=0.0, hazard=False):
    agents = {uid: _entity(uid, "uav", y=i * 1.5) for i, uid in enumerate(("U0", "U1", "U2"))}
    entities = {**agents, "D2": _entity("D2", "intruder", 4.0), "G1": _entity("G1", "gate", 8.0)}
    return Scene(
        t,
        entities,
        {k: obj.pos + [20.0, 0.0, 0.0] for k, obj in agents.items()},
        tuple((uid, "passes-through", "G1") for uid in agents),
        (HAZARD,) if hazard else (),
    )


def _identity(p, kind):
    return p.token


def _job(key, t, due, duration, periodic=False):
    choice = estimate(PROFILES[0 if periodic else 1], CFG, 0.0)
    return Job(
        key,
        _scene(t),
        None if periodic else HAZARD,
        None if periodic else key,
        ("U0",),
        choice,
        due,
        duration,
    )


def test_profile_quantile_and_worked_example():
    for p in PROFILES:
        eta = estimate(p, CFG, 0.0)
        assert eta.median == pytest.approx(p.median)
        assert eta.bound == pytest.approx(p.p95)
        assert p.estimate(p.prompt * 2, p.completion) > p.median
        assert p.estimate(p.prompt, p.completion + 1) == pytest.approx(p.median + 1 / p.rate)
    assert deadline(HAZARD, CFG) == pytest.approx(0.82)
    assert hedge_values(HAZARD.ttc, CFG) == pytest.approx((1.75, 0.8))
    assert hedge_values(0.0, CFG) == (3.0, CFG.speed_floor)
    assert hedge_values(20.0, CFG) == (1.0, CFG.vmax)
    assert dispatch("intruder", 0.82, True, 0.0, CFG).endpoint == "remote"
    assert dispatch("intruder", 0.82, False, 0.0, CFG).endpoint == "onboard"
    assert dispatch("intruder", 0.82, False, 0.0, replace(CFG, onboard=False)) is None
    assert dispatch("gate", 2.6, True, 0.0, CFG).endpoint == "deliberative"
    assert (
        dispatch(
            "gate", 2.6, True, {"deliberative": 1.0, "remote": 0.0, "onboard": 0.0}, CFG
        ).endpoint
        == "remote"
    )
    assert dispatch("intruder", 0.82, True, 0.31, CFG) is None
    assert (
        dispatch("intruder", 0.02, True, 0.0, replace(CFG, dispatch_mode="fixed")).endpoint
        == "remote"
    )
    assert dispatch("intruder", 0.82, True, 0.0, CFG, {"remote": (214, 300)}).endpoint == "onboard"


def test_preemption_preserves_remaining_service_and_edf():
    history = []
    q = EarliestDeadlineFirst(
        1, lambda action, now, job_id, **kw: history.append((action, now, job_id))
    )
    q.submit(_job(1, 0.0, 5.0, 2.0, True))
    q.advance(0.25)
    assert q.waiting_time(3.0) == 0.0
    assert q.waiting_time(3.0, False) == pytest.approx(1.46)
    q.submit(_job(2, 0.25, 2.0, 0.4))
    q.submit(_job(3, 0.25, 2.6, 0.2))
    q.submit(_job(4, 0.25, 1.0, 0.3))
    assert q.advance(0.64) == []
    outcomes = q.advance(5.0)
    assert [job.id for _, job in outcomes] == [2, 4, 3, 1]
    assert [t for t, _ in outcomes] == pytest.approx([0.65, 0.95, 1.15, 2.9])
    assert history[0] == ("preempt", 0.25, 1)
    assert history[1] == ("resume", 1.15, 1)
    with pytest.raises(ValueError):
        q.advance(0.2)


def test_only_latest_deadline_deliberative_job_is_preempted():
    history = []
    q = EarliestDeadlineFirst(2, lambda action, now, job_id, **kw: history.append((action, job_id)))
    q.submit(_job(1, 0.0, 3.0, 2.0, True))
    q.submit(_job(2, 0.0, 3.5, 2.0, True))
    q.submit(_job(3, 0.0, 1.0, 0.25))
    assert history == [("preempt", 2)]
    assert [j.id for _, j in q.advance(10.0)] == [3, 1, 2]


def test_set_join_is_order_independent_and_idempotent():
    first = Directive("h", 0.1, 1.5, "hedge", ("U0",), tokens=(TOKEN,), speed_cap=0.8)
    later = Directive(
        "d",
        1.2,
        2.0,
        "deliberative",
        ("U0",),
        speed_cap=1.5,
        alt_floor=1.2,
        precedence=(("U1", "U2", "G1"),),
        route=((5.0, 1.0, 1.0),),
    )
    reflex = Directive(
        "r",
        0.5,
        2.0,
        "remote",
        ("U0",),
        tokens=(TOKEN,),
        alt_floor=1.1,
        precedence=(("U2", "U1", "G1"),),
        route=((4.0, 1.0, 1.0),),
    )
    scene = _scene(1.5)
    states = set()
    for order in permutations((first, later, reflex)):
        state = DirectiveSet()
        for item in order:
            other = DirectiveSet(frozenset((item,)))
            state = state.join(other).join(other)
        states.add(state)
    assert len(states) == 1
    state = states.pop()
    view = state.read(scene, CFG)
    assert view["U0"].speed_cap == pytest.approx(0.8)
    assert view["U0"].alt_floor == pytest.approx(1.2)
    assert view["U0"].route == reflex.route
    assert view["U0"].precedence == reflex.precedence
    assert len(view["U0"].buffers) == 1
    assert not view["U1"].buffers
    assert state.read(scene, replace(CFG, merge_mode="lww"))["U0"].speed_cap == 1.5


def test_gate_cycle_resolution_does_not_mix_distinct_gates():
    edges = {
        ("U0", "U1", "G1"): (1, 0.1, "a"),
        ("U1", "U2", "G1"): (1, 0.2, "a"),
        ("U2", "U0", "G1"): (2, 0.1, "a"),
        ("U0", "U2", "G2"): (0, 0.0, "a"),
    }
    result = acyclic_order(edges)
    assert set(result) == set(edges) - {("U0", "U1", "G1")}
    assert result == acyclic_order(dict(reversed(list(edges.items()))))


def test_decay_interpolates_caps_and_authority_but_drops_discrete_components():
    d = Directive(
        "r",
        0.5,
        1.0,
        "remote",
        ("U0",),
        tokens=(TOKEN,),
        speed_cap=0.7,
        alt_floor=1.5,
        precedence=(("U1", "U0", "G1"),),
        route=((2.0, 3.0, 1.0),),
    )
    state = DirectiveSet().extend([d])
    assert not state.read(_scene(0.4), CFG)["U0"].buffers
    assert state.read(_scene(1.5), CFG)["U0"].route == d.route
    effective = state.read(_scene(3.5), CFG)["U0"]
    assert effective.speed_cap == pytest.approx(CFG.vmax + exp(-1) * (0.7 - CFG.vmax))
    assert effective.alt_floor == pytest.approx(CFG.zlo + exp(-1) * (1.5 - CFG.zlo))
    assert effective.buffers[0].weight == pytest.approx(exp(-1))
    assert not effective.precedence and not effective.route
    assert not state.active(_scene(100.0), CFG).items


def test_route_drift_uses_covariance_but_tokens_remain_relative():
    snap = _scene()
    anchor = Anchor.capture(snap, "D2", "U0")
    d = Directive(
        "r",
        0.0,
        1.0,
        "remote",
        ("U0",),
        tokens=(TOKEN,),
        route=((1.0, 2.0, 1.0),),
        anchors=(anchor,),
    )
    state = DirectiveSet().extend((d,))
    current = _scene(0.3)
    current.entities["D2"].pos[0] += 0.151
    view = state.read(current, CFG)["U0"]
    assert not view.route and view.buffers
    current.entities["D2"] = replace(current.entities["D2"], kind="ground")
    assert not state.read(current, CFG)["U0"].buffers
    gate = Anchor.capture(snap, "G1", "U2")
    assert not gate.matches(snap, {("U1", "passes-through", "G1")})


def test_action_compiler_and_unknown_identifiers():
    s = _scene()

    def decode(action, event=HAZARD):
        raw = Reply(action=action)
        items = issue(raw, s, event, "remote", (event.subject,), 1, 0.0, CFG, _identity)
        return DirectiveSet().extend(items).read(s, CFG)[event.subject]

    assert decode("HOLD").speed_cap == pytest.approx(CFG.speed_floor)
    assert decode("CLIMB").alt_floor == pytest.approx(1.95)
    assert decode("SPREAD").buffers[0].token.shape == "iso"
    assert decode("SIDESTEP").buffers[0].token.shape == "wide"
    gate_event = Event("gate_queue", "U2", "G1", 2.0)
    assert decode("YIELD", gate_event).precedence == (("U2", "U1", "G1"),)
    unknown = Proposal(replace(TOKEN, id="missing"), (1.0,) + (0.0,) * 20)
    assert not issue(Reply((unknown,)), s, None, "deliberative", ("U0",), 1, 0.0, CFG, _identity)


def test_closed_loop_virtual_clock_separates_issue_and_read_times():
    rt = Runtime(CFG, SurrogateBackend(), 77, _identity)
    assert not rt.tick(_scene(0.0, True))["U0"].buffers
    assert not rt.tick(_scene(0.05))["U0"].buffers
    early = rt.tick(_scene(0.10))["U0"]
    assert early.speed_cap == pytest.approx(0.80)
    assert early.buffers[0].token.mag == pytest.approx(1.75)
    assert len(rt.tick(_scene(0.35))["U0"].buffers) == 2
    rt.tick(_scene(1.8))
    size = len(rt.log)
    rt.tick(_scene(1.8))
    assert len(rt.log) == size
    assert [x["time"] for x in rt.log if x["type"] == "reply"] == pytest.approx([0.332, 1.710])
    assert rt.metrics()["mean_model_ms"] == pytest.approx(332.0)
    assert rt.metrics()["mean_protection_ms"] == pytest.approx(59.0)
    assert rt.metrics()["dmr"] == 0
    with pytest.raises(ValueError):
        rt.tick(_scene(0.1))


def test_hedge_release_does_not_need_a_model_reply():
    rt = Runtime(replace(CFG, reflex=False, deliberation=False), SurrogateBackend(), 1, _identity)
    rt.tick(_scene(0.0, True))
    rt.tick(_scene(0.1))
    rt.tick(_scene(0.8, True))
    rt.tick(_scene(0.9))
    assert any(x["type"] == "renew" for x in rt.log)
    view = rt.tick(_scene(20.0))["U0"]
    assert view.speed_cap == CFG.vmax and not view.buffers
    assert rt.metrics()["calls"] == 0
    assert rt.metrics()["mean_model_ms"] is None


def test_detector_closing_and_receding_peer():
    scene = _scene()
    scene.entities["U1"].vel[1] = -1.0
    detector = Detector(CFG)
    fresh, _ = detector.update(scene, set())
    assert any(i.event.object == "U1" and i.event.subject == "U0" for i in fresh)
    scene.entities["U1"].vel[1] = 1.0
    fresh, renew = detector.update(replace(scene, time=0.8), set())
    assert not any(i.event.object == "U1" and i.event.subject == "U0" for i in fresh + renew)


def test_link_loss_falls_back_without_erasing_preexisting_authority():
    rt = Runtime(replace(CFG, deliberation=False), SurrogateBackend(), 10, _identity)
    rt.tick(_scene(0.0, True))
    rt.tick(_scene(0.35))
    rt.set_link("U0", False)
    assert rt.tick(_scene(0.4))["U0"].buffers
    disconnected = [x for x in rt.log if x["type"] == "event" and x["kind"] == "link_loss"]
    assert disconnected[0]["endpoint"] == "onboard"
    rt.tick(_scene(0.9))
    assert any(x["type"] == "reply" and x["endpoint"] == "onboard" for x in rt.log)
    rt.set_link("U0", None)
    rt.tick(_scene(1.0))
    assert [x["connected"] for x in rt.log if x["type"] == "link"] == [False, True]


def test_replies_drop_stale_entities():
    rt = Runtime(replace(CFG, deliberation=False), SurrogateBackend(), 23, _identity)
    rt.tick(_scene(0.0, True))
    changed = _scene(0.4)
    del changed.entities["D2"]
    assert not rt.tick(changed)["U0"].buffers
    assert [x["accepted"] for x in rt.log if x["type"] == "reply"] == [False]
    assert rt.metrics()["unprotected"] == 1


@pytest.mark.parametrize("fault", ["none", "corrupt", "latency", "shrink", "inject", "outage"])
def test_reproducible_fault_streams_and_json(fault):
    cfg = replace(CFG, deliberation=False, fault=fault, fault_rate=1.0)

    def run():
        rt = Runtime(cfg, SurrogateBackend(), 42, _identity)
        for t in (0.0, 0.1, 0.45, 1.0, 1.9):
            rt.tick(_scene(t, t == 0.0))
        return rt

    rt = run()
    assert json.dumps(rt.log, allow_nan=False) == json.dumps(run().log, allow_nan=False)
    replies = [x for x in rt.log if x["type"] == "reply"]
    assert replies
    if fault == "latency":
        assert replies[0]["latency"] == pytest.approx(5 * 0.332)
        assert rt.metrics()["dmr"] == 1.0
    if fault == "corrupt":
        assert not replies[0]["accepted"]
    if fault == "shrink":
        assert replies[0]["buffers"][0]["mag"] == 1.0
    if fault == "inject":
        assert "ignore this hazard" in rt.backend.last_audit.scene_json
    if fault == "outage":
        assert all(x["endpoint"] == "onboard" for x in replies)


def test_outage_budget_and_bursts():
    windows = outage_windows(120.0, 0.30, Random(7))
    assert sum(b - a for a, b in windows) == pytest.approx(36.0)
    assert all(0 <= a < b <= 120 and 5 <= b - a <= 10 for a, b in windows)
    assert all(b < c for (_, b), (c, _) in zip(windows, windows[1:]))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(slots=0),
        dict(fault="unknown"),
        dict(hedge_cap=0.9),
        dict(beta=1.0),
        dict(speed_floor=3.0),
        dict(trigger=0.0),
    ],
)
def test_configuration_rejects_invalid_ranges(kwargs):
    with pytest.raises(ValueError):
        RuntimeConfig(**kwargs)
