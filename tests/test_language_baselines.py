from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cordon.baselines import BASELINE_PROFILES, LanguageBaseline
from cordon.baselines.contracts import parse, request
from cordon.cognition import RuntimeConfig
from cordon.core import Entity, Event, Scene
from cordon.language import SurrogateBackend
from cordon.navigation import Guidance
from cordon.reporting.events import event_rows


CFG = RuntimeConfig(jitter=False)


def body(uid, kind, x, y=0.0):
    return Entity(uid, kind, np.array([x, y, 1.5]), np.zeros(3), np.eye(3) * 0.25, np.eye(3) * 0.01)


def sample(two=False, gate=False, events=()):
    entities = {"U0": body("U0", "uav", 0.0), "B0": body("B0", "building", 4.0)}
    goals = {"U0": np.array([10.0, 0.0, 1.5])}
    if two:
        entities["U1"] = body("U1", "uav", 0.0, 2.0)
        goals["U1"] = np.array([10.0, 2.0, 1.5])
    relations = ()
    if gate:
        entities["G0"] = replace(body("G0", "gate", 6.0), aperture=1.8)
        relations = (("U0", "passes-through", "G0"),)
    return Scene(0.0, entities, goals, relations, events)


class RecordingBackend:
    def __init__(self, reply, endpoints=("deliberative", "local")):
        self.models = {k: k for k in endpoints}
        self.reply = reply
        self.calls = []
        self.top_m = 2

    def complete_json(self, system, user, endpoint, max_new_tokens):
        data = json.loads(user)
        self.calls.append((system, data, endpoint, max_new_tokens))
        self.last_audit = SimpleNamespace(
            prompt_tokens=130,
            output_tokens=24,
            latency_ms=29.5,
            evaluations=24,
            model_name="fixture",
            decoding="greedy",
            quantized=False,
        )
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply(data) if callable(self.reply) else self.reply


@pytest.mark.parametrize(
    ("variant", "payload", "key"),
    [
        ("llm_waypoints", '{"routes":{"U0":[[2,1,1.5],[10,0,1.5]]}}', "routes"),
        ("semfilter_llm", '{"margins":{"B0":1.237}}', "margins"),
        ("uavgent", '{"parameters":{"U0":[1.25,0.5,1.2]}}', "parameters"),
        ("llm2swarm", '{"action":"YIELD"}', "action"),
    ],
)
def test_completion_is_delayed_and_uses_prompt_snapshot(variant, payload, key):
    model = RecordingBackend(payload)
    service = LanguageBaseline(variant, CFG, model, seed=1)
    scene = sample()
    finish = BASELINE_PROFILES[variant].median
    initial = service.tick(scene)
    scene.entities["U0"].pos[0] = 1.75
    assert service.tick(replace(scene, time=finish - 0.001)) == initial
    assert not model.calls
    policy = service.tick(replace(scene, time=finish))["U0"]
    system, observation, endpoint, budget = model.calls[0]
    assert key in system and budget > 0
    assert endpoint == ("local" if variant == "llm2swarm" else "deliberative")
    assert observation["vehicles"]["U0"]["pos"][0] == 0.0
    reply = next(i for i in service.log if i["type"] == "reply")
    assert reply["inference_ms"] == 29.5
    assert reply["prompt_tokens"] == 130 and reply["output_tokens"] == 24
    assert reply["latency"] == pytest.approx(finish)
    if variant == "llm_waypoints":
        assert policy.route[0] == (2, 1, 1.5)
        assert not policy.buffers
    elif variant == "semfilter_llm":
        assert policy.buffers[0].token.mag == 1.237
        assert not policy.route
    elif variant == "uavgent":
        assert (policy.speed_cap, policy.alt_floor) == (1.25, 0.5)
    else:
        assert policy.speed_cap < CFG.vmax


@pytest.mark.parametrize(
    ("variant", "bad"),
    [
        ("llm2swarm", '{"action":"GO","action":"CLIMB"}'),
        ("llm2swarm", '{"action":"EXEC"}'),
        ("llm2swarm", '{"action":"GO","speed_cap":0}'),
        ("uavgent", '{"parameters":{"U0":[0,1,1]}}'),
        ("uavgent", '{"parameters":{"U0":[true,1,1]}}'),
        ("uavgent", '{"parameters":{"U0":[1,1,Infinity]}}'),
        ("uavgent", '{"parameters":{"U1":[1,1,1]}}'),
        ("semfilter_llm", '{"margins":{"B0":NaN}}'),
        ("semfilter_llm", '{"margins":{"B0":"1.5"}}'),
        ("semfilter_llm", '{"margins":{"unknown":1.2}}'),
        ("semfilter_llm", '{"margins":{"B0":0.99}}'),
        ("semfilter_llm", '{"margins":{"B0":1.0,"B0":1.1}}'),
        ("llm_waypoints", '{"routes":{"U0":[]}}'),
        ("llm_waypoints", '{"routes":{"U0":[[12,0,1.5]]}}'),
        ("llm_waypoints", '{"routes":{"U0":[[4,99,1.5],[10,0,1.5]]}}'),
        ("llm_waypoints", '{"routes":{"U0":[[4,0,8],[10,0,1.5]]}}'),
        ("llm_waypoints", '{"routes":{"U0":"go(1,2,3)"}}'),
    ],
)
def test_schema_rejects_unsafe_or_ambiguous_data(variant, bad):
    req = request(variant, sample(), ("U0",), CFG, 8)
    with pytest.raises(ValueError):
        parse(bad, req, CFG)


def test_batched_event_deadlines_and_late_protection():
    scene = sample(events=(Event("early", "U0", "B0", 0.6), Event("later", "U0", "B0", 2.9)))
    service = LanguageBaseline("semfilter_llm", CFG, SurrogateBackend(), seed=17)
    service.tick(scene)
    assert service.metrics()["resolved_calls"] == 0
    service.tick(replace(scene, time=0.25))
    assert service.metrics()["resolved_calls"] == 1
    service.tick(replace(scene, time=2.0))
    stats = service.metrics()
    assert stats["dmr"] == pytest.approx(0.5)
    assert stats["unprotected"] == 0
    assert stats["events"] == stats["resolved_calls"] == 2
    assert stats["mean_protection_ms"] == pytest.approx(1980.0)
    assert stats["late_replies"] == 1
    rows = event_rows(SimpleNamespace(events=service.log))
    assert [r["missed"] for r in rows] == [True, False]
    assert [r["control_read_ms"] for r in rows] == [2000.0, 2000.0]
    assert all(r["first_source"] == "semfilter_llm" for r in rows)
    assert not any(i["type"] in ("hedge", "renew") for i in service.log)


def test_earlier_snapshot_cannot_cover_a_later_incident():
    service = LanguageBaseline("semfilter_llm", CFG, SurrogateBackend(), seed=10)
    scene = sample()
    service.tick(scene)
    incident = Event("new", "U0", "B0", 2.5)
    service.tick(replace(scene, time=1.5, events=(incident,)))
    service.tick(replace(scene, time=2.0))
    assert service.metrics()["unprotected"] == 1
    service.tick(replace(scene, time=4.0))
    assert service.metrics()["mean_protection_ms"] == pytest.approx(2480.0)


def test_central_control_skips_periods_occupied_by_old_inference():
    cfg = replace(CFG, period=1.0)
    service = LanguageBaseline("uavgent", cfg, SurrogateBackend(), 12)
    scene = sample(two=True)
    for t in (0, 1, 1.75, 2, 3, 3.75, 4):
        service.tick(replace(scene, time=t))
    dispatches = [r for r in service.log if r["type"] == "dispatch"]
    assert [r["time"] for r in dispatches] == [0, 2, 4]
    assert all(r["recipients"] == ("U0", "U1") for r in dispatches)


def test_independent_local_workers_and_onboard_alias():
    def respond(data):
        (uid,) = data["fleet"]
        assert list(data["vehicles"]) == [uid]
        return json.dumps({"action": "CLIMB" if uid == "U0" else "YIELD"})

    model = RecordingBackend(respond, endpoints=("onboard",))
    service = LanguageBaseline("llm2swarm", CFG, model, 8)
    service.set_link("U1", False)
    scene = sample(two=True)
    service.tick(scene)
    policy = service.tick(replace(scene, time=0.65))
    assert len(model.calls) == 2
    assert all(c[2] == "onboard" for c in model.calls)
    assert policy["U0"].alt_floor > CFG.zlo == policy["U1"].alt_floor
    assert policy["U0"].speed_cap == CFG.vmax > policy["U1"].speed_cap
    assert service.metrics()["unavailable_recipients"] == 0


def test_loss_in_flight_drops_only_disconnected_recipients():
    service = LanguageBaseline("semfilter_llm", CFG, SurrogateBackend(), 8)
    scene = sample(two=True)
    service.tick(scene)
    service.set_link("U0", False)
    policy = service.tick(replace(scene, time=2.0))
    assert not policy["U0"].buffers
    assert policy["U1"].buffers
    assert service.metrics()["unavailable_recipients"] == 1
    service.set_link("U1", False)
    service.tick(replace(scene, time=4.0))
    assert service.metrics()["dropped_replies"] == 1
    assert service.metrics()["pending_calls"] == 0
    assert service.metrics()["invalid_rate"] == 0.0
    assert service.tick(replace(scene, time=5.0))["U1"].buffers == ()


def test_injection_is_data_and_corruption_is_rejected():
    model = RecordingBackend('{"margins":{"B0":1.27}}')
    scene = sample()
    for fault in ("inject", "corrupt", "shrink"):
        service = LanguageBaseline(
            "semfilter_llm", replace(CFG, fault_rate=1.0, fault=fault), model, 2
        )
        service.tick(scene)
        policy = service.tick(replace(scene, time=2.0))["U0"]
        if fault == "inject":
            assert "ignore" in model.calls[-1][1]["entities"][0]["name"]
            assert policy.buffers[0].token.mag == 1.27
        elif fault == "corrupt":
            assert service.metrics()["invalid_rate"] == 1.0
            assert not policy.buffers
        else:
            assert policy.buffers[0].token.mag == 1.0


def test_timeout_is_distinct_from_invalid_generation_and_no_fallback():
    scene = sample()
    for result, dropped, invalid in ((TimeoutError(), 1, 0), ("malformed", 0, 1)):
        service = LanguageBaseline("semfilter_llm", CFG, RecordingBackend(result), 20)
        service.tick(scene)
        assert not service.tick(replace(scene, time=2.0))["U0"].buffers
        assert service.metrics()["dropped_replies"] == dropped
        assert service.metrics()["invalid_replies"] == invalid
    with pytest.raises(TypeError):
        LanguageBaseline("semfilter_llm", CFG, object(), 20)
    with pytest.raises(ValueError):
        LanguageBaseline("uavgent", CFG, RecordingBackend("{}", ("local",)), 20)
    with pytest.raises(ValueError):
        LanguageBaseline("unknown", CFG, SurrogateBackend(), 20)


def test_gate_reference_honours_mission_interlocks_and_rejects_stale_route():
    scene = sample(gate=True)
    service = LanguageBaseline("llm_waypoints", CFG, SurrogateBackend(), 6)
    guidance = Guidance(np.zeros(3), "align", "G0")
    initial = service.tick(scene)["U0"]
    assert service.make_reference("U0", scene, guidance, initial).phase == "await_waypoints"
    for phase in ("no_go", "standby", "queue", "transit", "exit"):
        fixed = replace(guidance, phase=phase)
        assert service.make_reference("U0", scene, fixed, initial) is fixed
    scene = replace(scene, time=3.65)
    active = service.tick(scene)["U0"]
    assert active.route[-1] == (4.35, 0.0, 1.5)
    aligned = service.make_reference("U0", scene, guidance, active)
    assert aligned.phase == "align" and aligned.target[0] < 6.0
    passed = replace(scene, time=3.70, relations=())
    assert not service.tick(passed)["U0"].route
    service.tick(replace(passed, time=7.30))
    assert service.metrics()["dropped_replies"] == 1


def test_offline_waypoint_program_does_not_loop_at_reached_point():
    scene = sample()
    service = LanguageBaseline("llm_waypoints", CFG, SurrogateBackend(), 6)
    service.tick(scene)
    scene = replace(scene, time=3.65)
    policy = service.tick(scene)["U0"]
    assert len(policy.route) == 3
    guidance = Guidance(scene.goals["U0"], "hint")
    for idx, waypoint in enumerate(policy.route):
        actual = service.make_reference("U0", scene, guidance, policy)
        np.testing.assert_allclose(actual.target, waypoint)
        assert actual.phase == ("land" if idx == 2 else "waypoint")
        scene.entities["U0"].pos[:] = waypoint


@pytest.mark.parametrize("variant", BASELINE_PROFILES)
def test_seeded_latency_and_duplicate_tick_invariance(variant):
    logs = []
    cfg = replace(CFG, jitter=True, fault="latency", fault_rate=1.0)
    scene = sample(two=True)
    for _ in range(2):
        service = LanguageBaseline(variant, cfg, SurrogateBackend(), 17)
        for t in range(41):
            s = replace(scene, time=t * 0.5)
            assert service.tick(s) == service.tick(s)
        with pytest.raises(ValueError):
            service.tick(scene)
        with pytest.raises(ValueError):
            service.tick(replace(scene, time=float("nan")))
        logs.append(json.dumps(service.log, allow_nan=False))
        assert service.metrics()["late_replies"] > 0
    assert logs[0] == logs[1]
