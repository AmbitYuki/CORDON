from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cordon.learned import load_policy, train
from cordon.simulation import SCENARIOS, World, WorldConfig

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module", autouse=True)
def serial_cpu():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_schedule_is_balanced_and_reproducible():
    from cordon.learned.rollout import schedule

    first = [schedule(980, i) for i in range(12)]
    assert first == [schedule(980, i) for i in range(12)]
    assert first != [schedule(981, i) for i in range(12)]
    assert {item[0] for item in first[:6]} == set(SCENARIOS)
    assert {item[0] for item in first[6:]} == set(SCENARIOS)
    assert len({seed for _, seed in first}) == 12


def test_graph_padding_gate_and_permutation():
    from cordon.learned.gcbf import GraphController
    from cordon.learned.graph import encode

    cfg = WorldConfig(position_noise=0)
    scene = World("S4", 5, cfg, n=1).observe()
    ego = scene.entities["U0"]
    gate = scene.entities["G1"]
    other = replace(ego, pos=gate.pos)
    reduced = replace(scene, entities={ego.id: other, gate.id: gate})
    graph = encode(reduced, scene.goals, cfg)
    assert int(graph.mask.sum()) == 1
    assert graph.gap()[0, 0, 0].item() == pytest.approx(gate.aperture / 2 - cfg.radius, abs=1.0e-6)
    single = encode(replace(reduced, entities={ego.id: ego}), scene.goals, cfg)
    assert not single.mask.any()
    controller = GraphController(cfg)
    assert torch.isfinite(controller.decide(single)[0]).all()
    scene = World("S1", 5, cfg).observe()
    g = encode(scene, scene.goals, cfg)
    reverse = replace(scene, entities=dict(reversed(scene.entities.items())))
    permuted = encode(reverse, reverse.goals, cfg)
    torch.testing.assert_close(controller.barrier(g), controller.barrier(permuted))
    with pytest.raises(ValueError, match="target"):
        encode(scene, {}, cfg)


def test_graph_predictions_differentiate_through_both_uavs():
    from cordon.learned.gcbf import GraphController, masks
    from cordon.learned.graph import Graph, encode

    cfg = WorldConfig(position_noise=0.0, velocity_noise=0.0)
    scene = World("S1", 43, cfg, n=2).observe()
    graph = encode(scene, scene.goals, cfg)
    acceleration = torch.zeros((1, 2, 3), requires_grad=True)
    component = graph.advance(acceleration, cfg.dt).relative_v[0, 0, 0, 0]
    gradient = torch.autograd.grad(component, acceleration)[0]
    torch.testing.assert_close(gradient[0, :, 0], torch.tensor([-cfg.dt, cfg.dt]))
    contact = graph._replace(displacement=graph.displacement * 0.01)
    safe, unsafe = masks(Graph.concatenate([graph, contact]))
    assert not safe.any()
    assert unsafe[1].all() and not unsafe[0].any()
    model = GraphController(cfg)
    loss, _ = model.objective(graph)
    loss.backward()
    for block in (model.actor, model.barrier):
        assert sum(float(p.grad.norm()) for p in block.parameters()) > 0
    assert all(p.grad is None for p in model.slow.parameters())


def test_soft_projection_respects_ball_and_constraint():
    from cordon.learned.gcbf import soft_projection

    nominal = torch.zeros((1, 1, 3))
    rows = torch.tensor([[[1.0, 0.0, 0.0]]])
    projected = soft_projection(nominal, rows, torch.tensor([[1.0]]), 2.0)
    assert projected[0, 0, 0].item() == pytest.approx(40 / 41)
    saturated = soft_projection(nominal, rows, torch.tensor([[10.0]]), 2.0)
    assert saturated.norm().item() == pytest.approx(2.0)


def test_macpo_gae_bootstrap_and_cg():
    from cordon.learned.macpo import conjugate_gradient, generalized_advantage

    rewards = torch.tensor([1.0, 2.0])
    values = torch.tensor([0.0, 0.0, 4.0])
    torch.testing.assert_close(
        generalized_advantage(rewards, values, 0.5, 1.0), torch.tensor([3.0, 4.0])
    )
    hessian = torch.tensor([[3.0, 1.0], [1.0, 2.0]])
    gradient = torch.tensor([2.0, 6.0])
    direction = conjugate_gradient(lambda vector: hessian @ vector, gradient)
    torch.testing.assert_close(direction, torch.linalg.solve(hessian, gradient))


@pytest.mark.parametrize(("excess", "case"), [(-2.0, "free"), (0.5, "boundary"), (2.0, "recovery")])
def test_macpo_trust_region(excess, case):
    from cordon.learned.macpo import constrained_step

    g, b = torch.tensor([1.0, 1.0]), torch.tensor([1.0, 0.0])
    step, result = constrained_step(g, b, g, b, excess, 0.5)
    assert result == case
    assert step.norm().item() == pytest.approx(1.0)
    if case == "recovery":
        torch.testing.assert_close(step, -b)
    else:
        assert b @ step + excess <= 1.0e-6


@pytest.mark.parametrize("method", ["gcbf_plus", "macpo"])
def test_train_resume_checkpoint_and_inference(tmp_path, method):
    from cordon.learned.training import _new_model

    args = dict(method=method, seed=103, rollout_steps=8, episode_steps=24, checkpoint_every=2)
    rng = torch.get_rng_state()
    direct = train(**args, steps=32, out=tmp_path / "direct")
    assert torch.equal(torch.get_rng_state(), rng)
    path = train(**args, steps=8, out=tmp_path / "split")
    first = torch.load(path, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args["seed"])
        initial = _new_model(method, WorldConfig(), torch.device("cpu")).state_dict()
    prefixes = ("actor.", "barrier.") if method == "gcbf_plus" else ("actors.", "critic.")
    for prefix in prefixes:
        assert any(
            not torch.equal(first["model"][k], v)
            for k, v in initial.items()
            if k.startswith(prefix)
        )
    with path.with_suffix(".jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"updates":2}\n{"updates"')
    resumed = train(**args, steps=32, out=path.parent, resume=True)
    state = torch.load(resumed, map_location="cpu", weights_only=True)
    whole = torch.load(direct, map_location="cpu", weights_only=True)
    for key in whole["model"]:
        assert torch.equal(whole["model"][key], state["model"][key])
    assert direct.with_suffix(".jsonl").read_bytes() == path.with_suffix(".jsonl").read_bytes()
    assert json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["steps"] == 32
    if method == "macpo":
        records = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
        assert all(record["max_kl"] <= 0.012 for record in records)
        assert sum(record["accepted"] for record in records) > 0
    policy = load_policy(method, path)
    for n in (2, 24):
        scene = World("S6", 2, n=n).observe()
        targets = scene.goals
        actions = policy.act(scene, targets)
        altered = replace(
            scene, goals={uid: v * 20 for uid, v in targets.items()}, relations=(), events=()
        )
        repeated = policy.act(altered, targets)
        assert actions.keys() == targets.keys()
        for uid, command in actions.items():
            np.testing.assert_array_equal(command, repeated[uid])
            assert np.linalg.norm(command) <= 4.0 + 1.0e-7
    with pytest.raises(ValueError, match="Incompatible"):
        load_policy("macpo" if method == "gcbf_plus" else "gcbf_plus", path)
    with pytest.raises(ValueError, match="Resume"):
        train(**args, steps=48, out=path.parent, resume=True, cost_limit=0.3)


def test_search_uses_shared_heldout_layouts(tmp_path):
    from cordon.learned.search import train_with_search

    path = train_with_search("gcbf_plus", 8, 42, tmp_path, pilot_steps=4, episode_steps=2)
    report = tmp_path / "search" / "gcbf_plus" / "selection.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    assert len({data[key] for key in ("pilot_seed", "validation_seed", "seed")}) == 3
    layouts = [[row["layout_seed"] for row in item["validation"]] for item in data["candidates"]]
    assert layouts[0] == layouts[1] and len(layouts[0]) == 6
    settings = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["settings"]
    assert data["settings"].items() <= settings.items()
