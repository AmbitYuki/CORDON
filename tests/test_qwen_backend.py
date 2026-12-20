from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from cordon.config import load_config
from cordon.language import SurrogateBackend, TransformersBackend, prepare_request
from cordon.language import transformers_backend as hf
from cordon.language.models import example_scene
from cordon.language.weights import download_models, inspect_checkpoint


def test_model_profiles_have_consistent_roles():
    configs = Path(__file__).parents[1] / "configs"
    for name, main, remote in (
        ("qwen", "Qwen2.5-32B", "Qwen2.5-7B"),
        ("qwen_7b", "Qwen2.5-7B", "Qwen2.5-1.5B"),
        ("qwen_14b", "Qwen2.5-14B", "Qwen2.5-3B"),
        ("llama_8b", "Llama-3.1-8B", "Llama-3.1-8B"),
        ("llama_70b", "Llama-3.1-70B", "Llama-3.1-8B"),
    ):
        backend = load_config(configs / f"{name}.toml").model.build()
        assert isinstance(backend, TransformersBackend)
        assert backend.models["deliberative"].name == f"{main}-Instruct"
        assert backend.models["remote"].name == f"{remote}-Instruct"
        assert backend.models["onboard"].name == "Qwen2.5-1.5B-Instruct"
        assert backend.models["local"].name == "Qwen2.5-3B-Instruct"
        assert set(backend.quantize) == {"onboard", "local"}
    cpu = load_config(configs / "qwen_cpu.toml").model.build()
    assert cpu.device_map == "cpu" and cpu.dtype == "float32"
    assert len(set(cpu.models.values())) == 1 and not cpu.quantize


def test_ablation_scene_and_law():
    scene, event = example_scene()
    many = {
        f"I{i}": replace(scene.entities["I0"], id=f"I{i}", pos=np.array([3.0 + i, 0.0, 1.5]))
        for i in range(1, 6)
    }
    full = replace(scene, entities={**many, **scene.entities})
    baseline = SurrogateBackend(top_m=2)
    selective = baseline.propose(full, None, "deliberative")
    assert len(selective.proposals) == 2 and selective.proposals[0].token.id == "I0"
    assert sum(p > 0 for p in selective.proposals[0].probs) > 1
    baseline.salience = False
    expanded = baseline.propose(full, None, "deliberative")
    assert len(expanded.proposals) == 6
    assert expanded.proposals[0].token.id == "I1"
    assert len(prepare_request(full, event, "remote", 8, salience=False).records) == 3
    baseline.grammar = False
    unmasked = baseline.propose(full, None, "deliberative")
    assert sum(p > 0 for p in unmasked.proposals[0].probs) == 1
    assert baseline.last_audit.decoding == "point" and baseline.last_audit.invalid_outputs == 0


def test_raw_requires_local_model_and_declares_failures(tmp_path):
    scene, event = example_scene()
    backend = TransformersBackend({"remote": str(tmp_path / "missing"), "local": str(tmp_path)})
    with pytest.raises(RuntimeError, match="(?s)remote:.*local:"):
        backend.preflight()
    with pytest.raises(FileNotFoundError):
        backend.complete_json("s", "u", "remote")
    with pytest.raises(ValueError, match="endpoint"):
        backend.propose(scene, event, "local")
    with pytest.raises(ValueError):
        backend.complete_json("s", "u", "local", 0)
    assert backend.last_audit is None
    with pytest.raises(ValueError, match="quantize"):
        TransformersBackend({"local": str(tmp_path)}, quantize=("remote",))
    with pytest.raises(ValueError, match="dtype"):
        TransformersBackend({"local": str(tmp_path)}, dtype="int8")
    with pytest.raises(ValueError, match="repository"):
        download_models({"onboard": tmp_path / "unrecognized"})


def test_corrective_retry_includes_all_generation_work(tmp_path, monkeypatch):
    scene, event = example_scene()
    source = SurrogateBackend()
    expected = source.propose(scene, event, "remote")
    accepted = source.last_audit.output_json
    responses = iter(["{} wrong syntax", accepted])
    seen = []

    class Local:
        def __init__(self, *args, **kwargs):
            pass

        def greedy(self, system, user, limit):
            seen.append((system, user))
            return next(responses), 100, 16

    monkeypatch.setattr(hf, "_LocalModel", Local)
    model = TransformersBackend({"remote": str(tmp_path)}, grammar=False)
    reply = model.propose(scene, event, "remote")
    assert reply.proposals[0].token == expected.proposals[0].token
    assert list(reply.proposals[0].probs).count(1.0) == 1
    assert seen[1][0] != seen[0][0] and seen[1][1] == seen[0][1]
    audit = model.last_audit
    assert audit.attempts == 2 and audit.invalid_outputs == 1
    assert audit.rejected == ("{} wrong syntax",)
    assert audit.prompt_tokens == 200 and audit.output_tokens == 32
    assert model.metrics()["remote"]["calls"] == 1
    assert model.metrics()["remote"]["attempts"] == 2


def test_model_reuse_respects_precision(tmp_path, monkeypatch):
    loads = []

    class Local:
        def __init__(self, path, device_map, **kwargs):
            loads.append((path, device_map, kwargs))

        def greedy(self, *args):
            return "{}", 3, 2

    monkeypatch.setattr(hf, "_LocalModel", Local)
    model = TransformersBackend(
        {"remote": str(tmp_path), "onboard": str(tmp_path), "local": str(tmp_path)},
        dtype="bfloat16",
        quantize=("onboard", "local"),
    )
    for endpoint in model.models:
        model.complete_json("s", "u", endpoint)
    assert len(loads) == 2
    assert loads[0][2] == {"dtype": "bfloat16"}
    assert loads[1][2] == {"dtype": "bfloat16", "quantize": True}
    assert model.last_audit.quantized
    assert model.last_audit.load_ms == 0.0


def test_untrusted_shard_paths_are_rejected(tmp_path):
    pytest.importorskip("safetensors")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}), "utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"test": "../arbitrary.safetensors"}}), "utf-8"
    )
    with pytest.raises(ValueError, match="unsafe shard filename"):
        inspect_checkpoint(tmp_path)
