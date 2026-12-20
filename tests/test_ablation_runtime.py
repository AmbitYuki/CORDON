from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from cordon.cognition import Runtime, RuntimeConfig
from cordon.config import ABLATIONS, load_config
from cordon.core import Entity, Event, Scene
from cordon.language import SurrogateBackend, TransformersBackend
from cordon.language.request import InferenceAudit


def _scene(t=0.0, *, count=1, trigger=False):
    ego = Entity(
        "U0", "uav", np.array([0.0, 0.0, 1.5]), np.zeros(3), np.eye(3) * 0.02, np.zeros((3, 3))
    )
    entities = {ego.id: ego}
    for i in range(count):
        e = replace(ego, id=f"D{i}", kind="intruder", pos=ego.pos + [5.0 + i, 0, 0])
        entities[e.id] = e
    events = (Event("closing", "U0", "D0", 1.0),) if trigger else ()
    return Scene(t, entities, {"U0": ego.pos + [10.0, 0, 0]}, events=events)


def _runtime(backend, **changes):
    cfg = replace(RuntimeConfig(jitter=False, hedge=False, deliberation=False), **changes)
    return Runtime(cfg, backend, 19, lambda p, kind: p.token)


def test_table_six_variants_have_distinct_effective_settings():
    base = load_config()
    unique = set()
    for variant in ABLATIONS:
        settings = base.derive(variant=variant).as_dict()
        settings.pop("variant")
        fingerprint = json.dumps(settings, sort_keys=True)
        assert fingerprint not in unique, f"Duplicate configuration for {variant}"
        unique.add(fingerprint)
    assert len(unique) == 18
    assert base == load_config(), "Deriving a variant must preserve the base configuration"


@pytest.mark.parametrize(
    ("variant", "dominance", "filter_enabled"),
    [
        ("cordon", True, True),
        ("no_dominance", False, True),
        ("no_filter", True, False),
        ("no_floor", False, False),
    ],
)
def test_floor_switches_are_independent(variant, dominance, filter_enabled):
    cfg = load_config().derive(variant=variant)
    assert cfg.geometry.dominance is dominance
    assert cfg.experiment.filter is filter_enabled


def test_whole_scene_changes_request_and_simulated_global_service_time():
    def run(salience):
        backend = SurrogateBackend(top_m=2, salience=salience)
        runtime = _runtime(backend, deliberation=True)
        runtime.tick(_scene(count=5))
        runtime.tick(_scene(5.0, count=5))
        records = json.loads(backend.last_audit.scene_json)["entities"]
        dispatch = next(item for item in runtime.log if item["type"] == "dispatch")
        return records, dispatch

    short_records, short = run(True)
    full_records, full = run(False)
    assert len(short_records) == 2 and len(full_records) == 5
    assert full["tokens_in"] == short["tokens_in"] * 2.5
    assert full["tokens_out"] == short["tokens_out"] * 2.5
    assert full["median"] > short["median"] and full["bound"] > short["bound"]


def test_no_salience_keeps_the_local_reaction_prompt_bounded():
    backend = SurrogateBackend(top_m=4, salience=False)
    runtime = _runtime(backend)
    runtime.tick(_scene(count=9, trigger=True))
    runtime.tick(_scene(0.35, count=9))
    assert len(json.loads(backend.last_audit.scene_json)["local"]) == 3
    (job,) = [x for x in runtime.log if x["type"] == "dispatch"]
    assert job["endpoint"] == "remote" and job["median"] == pytest.approx(0.332)


@pytest.mark.parametrize("succeeds", [True, False])
def test_unconstrained_retry_reserves_service_and_counts_each_attempt(monkeypatch, succeeds):
    backend = TransformersBackend({"remote": "unused"}, grammar=False)
    calls = []

    def complete(system, user, endpoint, max_new_tokens):
        calls.append(system)
        text = "invalid"
        if succeeds and len(calls) == 2:
            text = json.dumps(
                {
                    "action": "SIDESTEP",
                    "id": "D0",
                    "tier": 2,
                    "mag": 1.3,
                    "shape": "wide",
                    "frame": "heading",
                    "ttl": 1.0,
                    "mode": "soft",
                }
            )
        return InferenceAudit(
            "transformers",
            endpoint,
            system,
            user,
            text,
            {},
            prompt_tokens=300,
            output_tokens=50,
            evaluations=50,
            latency_ms=128.0,
            load_ms=55.0 if len(calls) == 1 else 0.0,
            decoding="greedy",
        )

    monkeypatch.setattr(backend, "_raw", complete)
    runtime = _runtime(backend)
    runtime.tick(_scene(trigger=True))
    view = runtime.tick(_scene(0.35))["U0"]
    assert not view.buffers and len(calls) == 2
    assert any(x["type"] == "retry" for x in runtime.log)
    assert not any(x["type"] == "reply" for x in runtime.log)
    view = runtime.tick(_scene(0.7))["U0"]
    assert bool(view.buffers) is succeeds
    assert len(calls) == 2, "Each retry may generate a reply only once"
    stats = runtime.metrics()
    assert stats["calls"] == 1 and stats["generated_replies"] == 2
    assert stats["invalid_replies"] == (1 if succeeds else 2)
    assert stats["invalid_rate"] == (0.5 if succeeds else 1.0)
    assert stats["mean_inference_ms"] == 256.0 and stats["measured_calls"] == 1
    assert stats["dmr"] == 1.0, "A retry after the original deadline counts as a miss"
    (result,) = [item for item in runtime.log if item["type"] == "reply"]
    assert result["latency"] == pytest.approx(0.35 + 0.332)
    assert result["load_ms"] == 55
    assert result["prompt_tokens"] == 600 and result["output_tokens"] == 100
    assert result["accepted"] is succeeds


@pytest.mark.parametrize(
    ("scenario", "attempts", "invalid"),
    [("timeout", 0, 0), ("parse", 1, 1), ("corrupt", 1, 1), ("stale", 1, 0), ("valid", 1, 0)],
)
def test_invalid_outputs_are_distinct_from_staleness_and_unavailable_results(
    scenario, attempts, invalid
):
    class Adapter(SurrogateBackend):
        def propose(self, *args, **kwargs):
            if scenario == "timeout":
                raise TimeoutError
            if scenario == "parse":
                raise ValueError
            return super().propose(*args, **kwargs)

    fault = "corrupt" if scenario == "corrupt" else "none"
    runtime = _runtime(Adapter(), fault=fault, fault_rate=1.0)
    runtime.tick(_scene(trigger=True))
    runtime.tick(_scene(0.35, count=int(scenario != "stale")))
    stats = runtime.metrics()
    assert stats["generated_replies"] == attempts and stats["invalid_replies"] == invalid
    assert stats["invalid_rate"] == float(invalid)
    assert stats["mean_inference_ms"] is None and stats["measured_calls"] == 0
    assert stats["misses"] == int(scenario != "valid")
    json.dumps(runtime.log, allow_nan=False)
