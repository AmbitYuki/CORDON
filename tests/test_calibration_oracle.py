from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from math import inf

import numpy as np
import pytest

from cordon.calibration import (
    ProbeConfig,
    SceneOracle,
    batch_search,
    generate_records,
    lattice_search,
    load_records,
    save_records,
)
from cordon.core import CLASSES, LATTICE, Reply
from cordon.language import SurrogateBackend
from cordon.simulation import World


def test_parallel_bisection_matches_every_possible_threshold():
    thresholds = np.asarray([*LATTICE, 3.1])
    searches = batch_search(len(thresholds), lambda rows, mag: mag - thresholds[rows])
    assert [s.oracle for s in searches] == [*LATTICE, inf]
    assert max(len(s.trials) for s in searches) <= 5
    assert all(s.monotone is None for s in searches)


def test_common_random_numbers_and_all_rollouts_required():
    seeds = defaultdict(list)

    def clearance(magnitude, seed):
        seeds[magnitude].append(seed)
        return magnitude - (1.9 if len(seeds[magnitude]) == 5 else 1.5)

    search = lattice_search(clearance, 707, 5)
    assert search.oracle == 1.9
    assert all(len(set(row)) == 5 for row in seeds.values())
    assert len({tuple(row) for row in seeds.values()}) == 1


def test_exhaustive_search_identifies_nonmonotone_case():
    def clearance(magnitude, seed):
        return 0.01 if magnitude == 1.1 or magnitude >= 2.5 else -0.01

    fast = lattice_search(clearance, seed=7, rollouts=1)
    audited = lattice_search(clearance, seed=7, rollouts=1, exhaustive=True)
    assert fast.oracle == 2.5
    assert audited.oracle == 1.1
    assert audited.monotone is False
    assert len(audited.trials) == 21


def test_search_requires_well_formed_clearances():
    with pytest.raises(ValueError, match="finite"):
        lattice_search(lambda magnitude, seed: np.nan, seed=2)
    with pytest.raises(ValueError, match="clearance"):
        batch_search(3, lambda rows, mags: np.ones(4))
    with pytest.raises(ValueError, match="positive"):
        lattice_search(lambda mag, seed: 0.0, seed=3, rollouts=0)


@pytest.mark.parametrize("kind", CLASSES)
def test_reference_planner_is_batch_independent(kind):
    backend = SurrogateBackend()
    rows = generate_records(backend, kind, 4, 1001, rollouts=2, batch_size=4)
    serial = generate_records(backend, kind, 4, 1001, rollouts=2, batch_size=1)
    for left, right in zip(rows, serial, strict=True):
        assert left.key == right.key
        assert left.oracle == right.oracle
        assert left.proposal == right.proposal
        assert 4 <= len(left.trials) <= 5
        np.testing.assert_allclose(left.trials, right.trials, atol=1e-12)


def test_probe_records_exhaustive_crosscheck_and_round_trip(tmp_path):
    backend = SurrogateBackend()
    rows = generate_records(backend, "ground", 3, seed=61, rollouts=3, exhaustive=True)
    for r in rows:
        assert len(r.trials) == 21
        assert r.monotone is not None
        assert r.oracle == min((m for m, c in r.trials if c >= 0), default=inf)
    save_records(tmp_path / "labels.json", rows)
    assert load_records(tmp_path / "labels.json") == rows


def test_bad_probe_config_or_missing_token():
    class Empty:
        def propose(self, *_):
            return Reply()

    with pytest.raises(ValueError, match="proposal"):
        generate_records(Empty(), "building", 1, seed=100)
    with pytest.raises(ValueError, match="horizon"):
        ProbeConfig(horizon=0)
    with pytest.raises(ValueError, match="class"):
        generate_records(Empty(), "unknown", 1, seed=100)


def scene_case():
    world = World("S3", 741, n=2)
    truth = world.truth()
    reply = SurrogateBackend().propose(world.observe(), None, "deliberative")
    proposal = next(p for p in reply.proposals if truth.entities[p.token.id].kind == "intruder")
    return SceneOracle(truth, proposal, duration=0.1)


def test_scene_oracle_runs_real_three_dimensional_controls():
    case = scene_case()
    report = case.run(1.5, seed=9)
    assert report.ticks == 2 and report.clearance > 0
    assert report == case.run(1.5, seed=9)
    assert replace(case, use_filter=True).run(1.5, seed=9).ticks == 2
    row = case.record(seed=82, index=4, rollouts=1)
    assert row.source == "scene3d"
    assert row.key == ("intruder", 82, 4)
    assert row.oracle == 1.0


def test_scene_oracle_preserves_collision_sign_and_does_not_mutate_input():
    case = scene_case()
    peer = case.initial.entities["U0"]
    original = case.initial.entities["U1"]
    entities = dict(case.initial.entities, U1=replace(original, pos=peer.pos.copy()))
    overlap = replace(case, initial=replace(case.initial, entities=entities))
    result = overlap.run(1.5, seed=2)
    assert result.collision and result.ticks == 0 and result.clearance < 0
    assert overlap.record(seed=2, rollouts=1).oracle == inf
    assert not case.run(1.5, seed=2).collision


def test_scene_oracle_requires_consistent_horizons_and_unique_target():
    case = scene_case()
    with pytest.raises(ValueError, match="horizon"):
        replace(case, control=replace(case.control, horizon=4))
    with pytest.raises(ValueError, match="other"):
        replace(case, fixed=(case.proposal.token,))
    with pytest.raises(ValueError, match="lattice"):
        case.run(1.123, seed=2)
