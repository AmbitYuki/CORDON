from types import SimpleNamespace

import numpy as np
import pytest

from cordon.core import Entity, Event, Scene
from cordon.language import TransformersBackend, constrained_decode, prepare_request
from cordon.language import transformers_backend as hf


@pytest.fixture
def scene():
    ego = Entity("U0", "uav", np.zeros(3), np.zeros(3), np.eye(3), np.eye(3))
    obj = Entity("G", "gate", np.ones(3), np.zeros(3), np.eye(3), np.eye(3))
    return Scene(0.0, {"U0": ego, "G": obj}, {"U0": np.array([20.0, 0.0, 1.5])})


def test_multitoken_lattice_mass(scene):
    req = prepare_request(scene, None, "deliberative", 1)
    decoded = constrained_decode(
        req, (500,), lambda text: tuple(text.encode()), lambda prefix, allowed: [0.0] * len(allowed)
    )
    assert decoded.laws["G"] == pytest.approx([1 / 30] * 20 + [1 / 3])
    assert decoded.text.encode() == bytes(decoded.tokens)
    assert decoded.evaluations > 6


class _Tokenizer:
    chat_template = "example"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return (500, *messages[-1]["content"].encode())

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return text.encode()

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


class _Logits:
    def __getitem__(self, key):
        self.allowed = key[2]
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return [0.0] * len(self.allowed)


class _Cache:
    def __init__(self):
        self.tokens = []
        self.crops = 0

    def crop(self, n):
        self.crops += 1
        del self.tokens[n:]

    def get_seq_length(self):
        return len(self.tokens)


class _Model:
    device = "cpu"

    def __init__(self):
        self.cache = _Cache()

    def __call__(self, input_ids, past_key_values, use_cache, return_dict):
        assert use_cache and return_dict
        if past_key_values is None:
            self.cache = _Cache()
        else:
            assert past_key_values is self.cache
        self.cache.tokens.extend(input_ids[0])
        return SimpleNamespace(past_key_values=self.cache, logits=_Logits())


def test_model_adapter_and_kv_branch_reuse(scene, tmp_path, monkeypatch):
    from contextlib import nullcontext

    local = hf._LocalModel.__new__(hf._LocalModel)
    local.model = _Model()
    local.tokenizer = _Tokenizer()
    local.torch = SimpleNamespace(
        inference_mode=nullcontext, long=int, tensor=lambda x, **kwargs: x
    )
    calls = []

    def load(path, device_map):
        calls.append(path)
        return local

    monkeypatch.setattr(hf, "_LocalModel", load)
    backend = TransformersBackend({"deliberative": str(tmp_path), "remote": str(tmp_path)})
    full = backend.propose(scene, None, "deliberative")
    assert full.proposals[0].token.mag == 3.0
    assert backend.last_audit.evaluations > 0 and backend.last_audit.output_tokens > 10
    reflex = backend.propose(scene, Event("gate_queue", "U0", "G", 1.2), "remote")
    assert reflex.action == "HOLD" and len(reflex.proposals) == 1
    assert local.model.cache.crops > 3 and calls == [tmp_path]
    assert bytes(local.model.cache.tokens[1:]).endswith(b'"mode":"')


def test_model_path_is_local_only(tmp_path, scene):
    backend = TransformersBackend({"remote": str(tmp_path / "absent")})
    with pytest.raises(FileNotFoundError):
        backend.propose(scene, Event("gate_queue", "U0", "G", 1.2), "remote")
    with pytest.raises(ValueError):
        backend.propose(scene, None, "deliberative")
