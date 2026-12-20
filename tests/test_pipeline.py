from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pytest

from cordon.cli import main
from cordon.config import FAULTS, LEARNED, SCENARIOS, VARIANTS, load_config
from cordon.experiments.audit import inspect_scene, worked_example
from cordon.experiments.episode import Episode, simulate
from cordon.experiments.replay import verify
from cordon.navigation import Mission, visibility_path
from cordon.core import Effective, Obstacle
from cordon.reporting.events import event_rows, event_table
from cordon.simulation import World

ROOT = Path(__file__).resolve().parents[1]


def quick():
    return load_config(ROOT / "configs/quick.toml")


def test_numerical_example():
    answer = worked_example()
    assert answer["mode"] == 1.7
    assert answer["quantile"] == 1.9
    assert answer["calibrated"] == pytest.approx(2.261)
    assert answer["axis_multipliers"] == pytest.approx([3.0, 2.261, 2.261])
    assert answer["min_eig_compiled_minus_floor"] >= 0
    assert answer["min_eig_cap_minus_compiled"] >= 0
    assert answer["deadline_seconds"] == pytest.approx(0.82)
    assert answer["link_up"] == "remote" and answer["link_down"] == "onboard"
    assert answer["hedge_mag"] == pytest.approx(1.75)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_roundtrip_each_scenario(scenario, tmp_path):
    config = quick().derive(seconds=0.2)
    ep = simulate(config, scenario, 8)
    ep.save(tmp_path)
    copy = Episode.load(tmp_path)
    assert verify(copy)["max_position_error"] == 0
    assert ep.summary == copy.summary
    assert len(copy.actions) == 4
    assert copy.summary["agent_steps"] == 4 * len(copy.metadata["agents"])
    assert copy.summary["outcome"] == "timeout"
    assert copy.summary["goal_time"] is None
    assert copy.summary["pi"] is None


def test_replay_rejects_inconsistent_position():
    ep = simulate(quick().derive(seconds=0.2), "S1", 25)
    ep.frames[-1]["p"]["U0"][1] += 1e-4
    with pytest.raises(ValueError, match="mismatch"):
        verify(ep)


@pytest.mark.parametrize("variant", VARIANTS)
def test_component_switches(variant):
    cfg = quick().derive(seconds=0.1, variant=variant)
    if variant in LEARNED:
        cfg = replace(cfg, learning=replace(cfg.learning, checkpoint_dir="nonexistent"))
        with pytest.raises(FileNotFoundError, match=variant):
            simulate(cfg, "S6", 7, n=2)
        return
    trial = simulate(cfg, "S6", 7, n=2)
    assert trial.summary["variant"] == variant
    assert (
        trial.summary["calls"] == 0
        if variant in ("mpc_cbf", "hedge_only", "floor", "no_deliberation")
        else trial.summary["calls"] >= 1
    )
    if variant == "no_filter":
        assert trial.frames[-1]["pilots"]["U1"]["filter"] == "Disabled"
    if variant in {"quantile", "mode"}:
        assert cfg.model.mode == variant
    if variant == "mpc_cbf":
        assert trial.summary["dmr"] is None


@pytest.mark.parametrize("fault", FAULTS)
def test_fault_configuration(fault):
    derived = quick().derive(seconds=0.1, fault=fault)
    assert derived.cognition.episode_seconds == 0.1
    assert derived.cognition.fault == fault
    assert simulate(derived, "S3", 17, capture=False).summary["fault"] == fault


def test_repeated_run_and_late_read_time():
    c = quick().derive(seconds=2.0)
    one, two = (simulate(c, "S3", 7) for _ in range(2))
    assert one.summary == two.summary
    assert one.actions == two.actions
    assert one.events == two.events
    rows = event_rows(one)
    assert len(rows) == one.summary["events"] > 0
    assert all(
        r["control_read_ms"] >= r["protect_ms"] - 1e-8 for r in rows if r["protect_ms"] is not None
    )
    assert sum(r["n"] for r in event_table(rows)) == len(rows)


def test_mission_reservation_and_no_go():
    world = World("S4", 7, n=2)
    scene = world.observe()
    mission = Mission(scene, 0.35, 4.0)
    policy = Effective((), 2.0, 0.35, (("U0", "U1", "G1"),))
    mission.update(scene, dict.fromkeys(scene.goals, policy), world.passed)
    assert mission.owners["G1"] == "U1"
    assert mission.guide("U0", scene, policy, (), False).phase == "standby"
    assert mission.guide("U1", scene, policy, (), False).phase == "align"
    command = mission.guide("U1", scene, policy, (), True)
    assert command.phase == "no_go"
    np.testing.assert_allclose(command.target, scene.entities["U1"].pos)


def test_static_visibility():
    start, goal = np.array([0.0, 0.0, 1.5]), np.array([8.0, 0.0, 1.5])
    center = (start + goal) / 2
    obj = Obstacle("S", "building", center, np.zeros(3), np.zeros(3), np.eye(3))
    route = visibility_path(start, goal, (obj,), 0.35, 4.0)
    assert len(route) > 1
    for p, q in zip((start, *route[:-1]), route, strict=True):
        samples = np.linspace(p, q, 500)
        assert np.linalg.norm(samples - center, axis=1).min() >= 1.0
    assert len(visibility_path(start, goal, (replace(obj, kind="intruder"),), 0.35, 4.0)) == 1


def test_dump_inspection():
    dump = inspect_scene(quick(), "S6", 7)
    assert len(dump["audit"]) == 8
    assert all(min(record["min_eig_gap"]) >= -1e-10 for record in dump["audit"])


@pytest.mark.parametrize(
    "bad",
    [
        "[sim]\nx=1",
        "[control]\ninvalid=2",
        "[geometry]\nradius=0.2",
        "[experiment]\nplan_stride=0",
        "[model]\nmode='unknown'",
    ],
)
def test_bad_toml(tmp_path, bad):
    file = tmp_path / "cfg.toml"
    file.write_text(bad)
    with pytest.raises(ValueError):
        load_config(file)


def test_cli_local_replay(tmp_path):
    assert main(["episode", "--scenario", "S2", "--seconds", "0.15", "--out", str(tmp_path)]) == 0
    assert main(["verify", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "verification.json").read_text())["ticks"] == 3
    assert (tmp_path / "flight.png").stat().st_size > 1000
    text = (tmp_path / "replay.html").read_text(encoding="utf-8")
    assert "__FLIGHT_RECORDS__" not in text
    assert "https://" not in text


def test_cli_separate_calibration_and_control(tmp_path):
    fit = tmp_path / "fit"
    assert main(["calibrate", "--count", "10", "--rollouts", "1", "--out", str(fit)]) == 0
    assert (
        main(
            [
                "episode",
                "--factors",
                str(fit / "factors.json"),
                "--seconds",
                "0.1",
                "--out",
                str(tmp_path / "flight"),
                "--no-report",
            ]
        )
        == 0
    )
    meta = json.loads((tmp_path / "flight" / "metadata.json").read_text())
    assert meta["factors"] == json.loads((fit / "factors.json").read_text())


def test_filter_ignores_added_hard_semantic_constraint():
    from cordon.geometry import Compiler
    from cordon.control import Controller
    from cordon.core import Token, Weighted

    cfg = quick()
    world = World("S3", 7, n=2)
    scene = world.observe()
    scene.entities["D1"] = replace(
        scene.entities["D1"], pos=scene.entities["U0"].pos + np.array([1.2, 0.0, 0.0])
    )
    frame = Compiler(cfg.geometry).prepare(scene)
    token = Token("D1", 3, 3.0, "long", "heading", 2.0, "hard")
    enlarged = frame.compile("U0", (Weighted(token),), check=False)
    plain = frame.compile("U0", (), check=False)
    assert len(enlarged.obstacles) > len(plain.obstacles)
    controller = Controller(cfg.control)
    ref = np.array([1.7, 3.6, 0.4])
    before = controller.filter(scene.entities["U0"], ref, plain.obstacles)
    after = controller.filter(scene.entities["U0"], ref, enlarged.obstacles)
    np.testing.assert_allclose(before.u, after.u)
    assert before.min_residual == after.min_residual
    assert before.constraints == after.constraints
