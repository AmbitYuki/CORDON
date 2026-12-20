from contextlib import contextmanager
import json
from pathlib import Path
import shutil

import pytest

from cordon.core import LATTICE
from cordon.language import TransformersBackend
from cordon.language.models import example_scene, main
from cordon.language.transformers_backend import _Forward
from cordon.language.weights import inspect_checkpoint, download_models


@contextmanager
def isolated_torch(torch):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(33)
            yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    with isolated_torch(torch):
        directory = tmp_path_factory.mktemp("tiny_qwen")
        special = ["<pad>", "<unk>", "<eos>", "<bos>"]
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab = {token: i for i, token in enumerate(special + alphabet)}
        tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            pad_token=special[0],
            unk_token=special[1],
            eos_token=special[2],
            bos_token=special[3],
            chat_template=(
                "{% for message in messages %}{{ message['role'] + ' ' + message['content'] }}"
                "{{ eos_token }}{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
            ),
        )
        fast.save_pretrained(directory)
        config = Qwen2Config(
            vocab_size=len(fast),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=4096,
            pad_token_id=fast.pad_token_id,
            bos_token_id=fast.bos_token_id,
            eos_token_id=fast.eos_token_id,
            tie_word_embeddings=False,
        )
        Qwen2ForCausalLM(config).save_pretrained(
            directory, safe_serialization=True, max_shard_size="30KB"
        )
        yield directory


@pytest.fixture(scope="module")
def backend(tiny_checkpoint):
    return TransformersBackend(
        {key: str(tiny_checkpoint) for key in ("deliberative", "remote", "onboard", "local")},
        device_map="cpu",
        dtype="float32",
    )


def test_real_qwen_forward_and_masked_grammar(backend):
    checkpoint = backend.preflight()
    assert checkpoint["onboard"]["architecture"] == "qwen2"
    assert checkpoint["deliberative"]["shards"] > 1
    assert checkpoint["remote"]["weight_bytes"] > 0
    scene, event = example_scene()
    reply = backend.propose(scene, None, "deliberative", annotations={"I0": "Intruder → U0"})
    audit = backend.last_audit
    assert len(reply.proposals) == 1
    assert audit.decoding == "constrained"
    assert audit.evaluations > 0 and audit.latency_ms > 0
    assert audit.prompt_tokens > audit.output_tokens
    assert json.loads(audit.output_json)["buffers"][0]["id"] == "I0"
    assert len(audit.laws["I0"]) == len(LATTICE)
    assert all(p > 0 for p in audit.laws["I0"])
    assert sum(audit.laws["I0"]) == pytest.approx(1.0)
    for endpoint in ("remote", "onboard"):
        reflex = backend.propose(scene, event, endpoint)
        assert reflex.action is not None
        assert backend.last_audit.load_ms == 0.0
    assert len(backend._loaded) == 1


def test_branch_cache_matches_independent_forward_passes(backend):
    local, _ = backend._acquire("remote")
    torch = local.torch
    scorer = _Forward(local.model, torch)
    allowed = (3, 17, 21, 22)
    for prefix in ((4, 5, 6), (4, 5, 6, 7, 9), (4, 5, 8), (4, 5), (4, 5), (9, 10)):
        actual = scorer(prefix, allowed)
        with torch.inference_mode():
            raw = local.model(input_ids=torch.tensor([prefix]), use_cache=False).logits
            fresh = raw[0, -1, list(allowed)].tolist()
        assert actual == pytest.approx(fresh, abs=1e-6)
        assert scorer.past.get_seq_length() == len(prefix)


def test_free_generation_uses_only_the_continuation(backend, monkeypatch):
    local, _ = backend._acquire("local")
    monkeypatch.setattr(local.model.generation_config, "do_sample", True)
    monkeypatch.setattr(local.model.generation_config, "temperature", 0.7)
    prompt = local._chat("JSON only.", "example")
    text = backend.complete_json("JSON only.", "example", "local", max_new_tokens=8)
    audit = backend.last_audit
    assert audit.output_json == text
    assert audit.decoding == "greedy" and audit.prompt_tokens == len(prompt)
    assert 1 <= audit.output_tokens <= 8
    assert backend.complete_json("JSON only.", "example", "local", max_new_tokens=8) == text
    assert backend.metrics()["local"]["calls"] >= 2
    with pytest.raises(RuntimeError, match="context"):
        backend.complete_json("A", "B", "local", max_new_tokens=4096)


def test_untrained_qwen_rejects_invalid_raw_output(tiny_checkpoint):
    scene, event = example_scene()
    raw = TransformersBackend({"remote": str(tiny_checkpoint)}, device_map="cpu", grammar=False)
    with pytest.raises(ValueError, match="one retry"):
        raw.propose(scene, event, "remote")
    assert raw.last_audit.attempts == raw.last_audit.invalid_outputs == 2
    assert raw.metrics()["remote"]["calls"] == 1


def test_cli_offline_probe(tiny_checkpoint, tmp_path, capsys):
    cpu = Path(__file__).parents[1] / "configs/qwen_cpu.toml"
    out = tmp_path / "outputs" / "probe.json"
    assert (
        main(
            [
                "probe",
                "--config",
                str(cpu),
                "--endpoint",
                "remote",
                "--path",
                str(tiny_checkpoint),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == json.loads(out.read_text("utf-8"))
    report = json.loads(out.read_text("utf-8"))
    assert report["outputs"]["remote"]["audit"]["backend"] == "transformers"
    assert report["outputs"]["remote"]["reply"]["action"]


def test_preflight_validates_every_shard_and_tokenizer(tiny_checkpoint, tmp_path):
    root = tmp_path / "checkpoint"
    shutil.copytree(tiny_checkpoint, root)
    (root / "tokenizer.json").unlink()
    with pytest.raises(FileNotFoundError, match="vocabulary"):
        inspect_checkpoint(root)
    shard = next(root.glob("*.safetensors"))
    shard.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="incomplete"):
        inspect_checkpoint(root)
    shard.unlink()
    with pytest.raises(FileNotFoundError, match="shard"):
        inspect_checkpoint(root)


def test_pinned_download_is_explicit_and_reused(tiny_checkpoint, monkeypatch, tmp_path):
    import huggingface_hub as hub

    sha = "a" * 40
    requests = []

    def info(self, repo_id, revision):
        assert repo_id == "Qwen/Qwen2.5-0.5B-Instruct" and revision == sha
        return type("Commit", (), {"sha": sha})()

    def fetch(**kwargs):
        requests.append(kwargs)
        assert kwargs["revision"] == sha
        assert "*.py" not in kwargs["allow_patterns"]
        assert "*.bin" not in kwargs["allow_patterns"]
        shutil.copytree(tiny_checkpoint, kwargs["local_dir"], dirs_exist_ok=True)

    monkeypatch.setattr(hub.HfApi, "model_info", info)
    monkeypatch.setattr(hub, "snapshot_download", fetch)
    destination = tmp_path / "Qwen2.5-0.5B-Instruct"
    paths = {"remote": destination, "onboard": destination}
    first = download_models(paths, revision=sha)
    assert first["remote"]["revision"] == sha
    assert download_models(paths, revision=sha) == first
    assert len(requests) == 1
    with pytest.raises(FileExistsError):
        download_models(paths, revision="b" * 40)
