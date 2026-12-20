from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from importlib.util import find_spec
import inspect
import json
from pathlib import Path
from time import perf_counter

from ..core import Event, Reply, Scene
from .decoder import constrained_decode
from .grammar import TokenIds
from .request import InferenceAudit, Request, prepare_request, validate_output
from .weights import preflight_models, select_models

DTYPES = ("auto", "float32", "float16", "bfloat16")


def _common_length(previous: TokenIds, current: TokenIds) -> int:
    return next(
        (i for i, (a, b) in enumerate(zip(previous, current)) if a != b),
        min(len(previous), len(current)),
    )


def _check_context(model, total: int) -> None:
    limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if limit and total > limit:
        raise RuntimeError(f"request requires {total} tokens, exceeding model context {limit}")


class _Forward:
    """A request-scoped causal scorer that reuses only the verified common prefix."""

    def __init__(self, model, torch):
        self.model = model
        self.torch = torch
        self.past = None
        self.history: TokenIds = ()
        fn = getattr(model, "forward", model)
        args = inspect.signature(fn).parameters
        self.options = {"logits_to_keep": 1} if "logits_to_keep" in args else {}

    def _resume(self, prefix: TokenIds) -> int:
        if self.past is None:
            return 0
        common = min(_common_length(self.history, prefix), len(prefix) - 1)
        if common:
            try:
                self.past.crop(common)
                if self.past.get_seq_length() == common:
                    return common
            except (ValueError, NotImplementedError):
                pass
        self.past, self.history = None, ()
        return 0

    def __call__(self, prefix: TokenIds, allowed: TokenIds) -> list[float]:
        if not prefix:
            raise ValueError("empty language model prefix")
        _check_context(self.model, len(prefix))
        torch = self.torch
        with torch.inference_mode():
            common = self._resume(prefix)
            ids = torch.tensor([prefix[common:]], dtype=torch.long, device=self.model.device)
            out = self.model(
                input_ids=ids,
                past_key_values=self.past,
                use_cache=True,
                return_dict=True,
                **self.options,
            )
            cache = out.past_key_values
            if (
                callable(getattr(cache, "crop", None))
                and callable(getattr(cache, "get_seq_length", None))
                and cache.get_seq_length() == len(prefix)
            ):
                self.history, self.past = prefix, cache
            else:
                self.history, self.past = (), None
            return out.logits[0, -1, list(allowed)].float().cpu().tolist()


def _quantization(torch, compute_dtype):
    try:
        if find_spec("bitsandbytes") is None:
            raise ImportError("missing bitsandbytes")
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "4-bit endpoints require bitsandbytes. Install the quantization extra"
        ) from exc
    if compute_dtype == "auto":
        if torch.cuda.is_available():
            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            compute_dtype = torch.float32
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


class _LocalModel:
    def __init__(self, path: Path, device_map: str, *, dtype: str = "auto", quantize: bool = False):
        if not path.is_dir():
            raise FileNotFoundError(f"local model directory does not exist: {path}")
        try:
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("install the optional 'models' dependencies") from exc
        self.torch = torch
        offline = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), **offline)
        if not self.tokenizer.chat_template:
            raise RuntimeError(f"missing instruction chat template in {path}")
        precision = "auto" if dtype == "auto" else getattr(torch, dtype)
        version = tuple(map(int, transformers.__version__.split(".")[:2]))
        options = {"dtype" if version >= (4, 56) else "torch_dtype": precision}
        if quantize:
            options["quantization_config"] = _quantization(torch, precision)
        model, report = AutoModelForCausalLM.from_pretrained(
            str(path),
            device_map=device_map,
            use_safetensors=True,
            output_loading_info=True,
            **offline,
            **options,
        )
        for issue in ("missing_keys", "mismatched_keys", "error_msgs"):
            if report.get(issue):
                raise RuntimeError(f"incomplete model in {path}: {issue} {report[issue][:3]}")
        self.model = model.eval()
        if quantize and not getattr(self.model, "is_loaded_in_4bit", False):
            raise RuntimeError(f"4-bit loading was requested but not active for {path}")

    def _chat(self, system: str, user: str) -> TokenIds:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        return tuple(ids)

    def prompt_ids(self, req: Request) -> TokenIds:
        return self._chat(req.system, req.user)

    def generate(self, req: Request):
        @lru_cache(maxsize=256)
        def encode(fragment: str) -> TokenIds:
            return tuple(self.tokenizer.encode(fragment, add_special_tokens=False))

        prompt = self.prompt_ids(req)
        decoded = constrained_decode(req, prompt, encode, _Forward(self.model, self.torch))
        text = self.tokenizer.decode(
            list(decoded.tokens), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if json.loads(text) != json.loads(decoded.text):
            raise RuntimeError("tokenizer failed the constrained JSON round-trip")
        return decoded, len(prompt)

    def greedy(self, system: str, user: str, max_new_tokens: int) -> tuple[str, int, int]:
        from transformers import GenerationConfig

        torch = self.torch
        prompt = self._chat(system, user)
        _check_context(self.model, len(prompt) + max_new_tokens)
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, list) else eos
        generation = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=pad,
            eos_token_id=eos,
        )
        options = {}
        if "use_model_defaults" in inspect.signature(self.model.generate).parameters:
            options["use_model_defaults"] = False
        with torch.inference_mode():
            ids = torch.tensor([prompt], dtype=torch.long, device=self.model.device)
            sequence = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                generation_config=generation,
                do_sample=False,
                num_beams=1,
                **options,
            )
            continuation = sequence[0, len(prompt) :].cpu().tolist()
        text = self.tokenizer.decode(
            continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return text, len(prompt), len(continuation)


@dataclass(slots=True)
class _Totals:
    calls: int = 0
    attempts: int = 0
    invalid_outputs: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    evaluations: int = 0
    latency_ms: float = 0.0
    load_ms: float = 0.0

    def add(self, audit: InferenceAudit) -> None:
        self.calls += 1
        self.attempts += audit.attempts
        self.invalid_outputs += audit.invalid_outputs
        self.prompt_tokens += audit.prompt_tokens or 0
        self.output_tokens += audit.output_tokens or 0
        self.evaluations += audit.evaluations or 0
        self.latency_ms += audit.latency_ms or 0.0
        self.load_ms += audit.load_ms or 0.0


class TransformersBackend:
    """Offline Hugging Face inference. Weights are loaded once per path and precision."""

    def __init__(
        self,
        models: dict[str, str],
        top_m: int = 8,
        *,
        device_map: str = "auto",
        dtype: str = "auto",
        quantize: tuple[str, ...] = (),
        grammar: bool = True,
        salience: bool = True,
    ):
        if top_m <= 0:
            raise ValueError("top_m must be positive")
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}")
        if not isinstance(device_map, str) or not device_map.strip():
            raise ValueError("device_map must specify a device or placement policy")
        if isinstance(quantize, str) or set(quantize) - set(models):
            raise ValueError("quantize must list configured endpoint names")
        self.models = {k: p.resolve() for k, p in select_models(models).items()}
        self.top_m = top_m
        self.device_map = device_map
        self.dtype = dtype
        self.quantize = tuple(quantize)
        self.grammar = grammar
        self.salience = salience
        self.last_audit: InferenceAudit | None = None
        self._loaded: dict[tuple[Path, bool], _LocalModel] = {}
        self._totals: dict[str, _Totals] = {}

    def preflight(self, endpoints: Iterable[str] | None = None) -> dict[str, dict]:
        info = preflight_models(self.models, endpoints)
        for endpoint, checkpoint in info.items():
            checkpoint.update(
                dtype=self.dtype, quantized=endpoint in self.quantize, device_map=self.device_map
            )
        return info

    def metrics(self) -> dict[str, dict]:
        return {name: asdict(stats) for name, stats in self._totals.items()}

    def _record(self, audit: InferenceAudit):
        self.last_audit = audit
        self._totals.setdefault(audit.endpoint, _Totals()).add(audit)

    def _acquire(self, endpoint: str) -> tuple[_LocalModel, float]:
        if endpoint not in self.models:
            raise ValueError(f"no local model configured for {endpoint}")
        path = self.models[endpoint]
        quantize = endpoint in self.quantize
        key = (path, quantize)
        if key in self._loaded:
            return self._loaded[key], 0.0
        options = {}
        if self.dtype != "auto":
            options["dtype"] = self.dtype
        if quantize:
            options["quantize"] = True
        start = perf_counter()
        try:
            self._loaded[key] = _LocalModel(path, self.device_map, **options)
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError(f"failed to load {endpoint} from {path}: {exc}") from exc
        return self._loaded[key], (perf_counter() - start) * 1000.0

    def _raw(self, system: str, user: str, endpoint: str, max_new_tokens: int) -> InferenceAudit:
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        model, load_ms = self._acquire(endpoint)
        start = perf_counter()
        text, prompt, emitted = model.greedy(system, user, max_new_tokens)
        return InferenceAudit(
            "transformers",
            endpoint,
            system,
            user,
            text,
            {},
            prompt_tokens=prompt,
            output_tokens=emitted,
            evaluations=emitted,
            latency_ms=(perf_counter() - start) * 1000.0,
            load_ms=load_ms,
            decoding="greedy",
            model_name=self.models[endpoint].name,
            quantized=endpoint in self.quantize,
        )

    def complete_json(
        self, system: str, user: str, endpoint: str, max_new_tokens: int = 512
    ) -> str:
        """Return the unedited greedy completion. The caller owns schema validation."""
        self.last_audit = None
        audit = self._raw(system, user, endpoint, max_new_tokens)
        self._record(audit)
        return audit.output_json

    def _unconstrained(self, req: Request, scene: Scene) -> Reply:
        system = req.system
        limit = max(256, 128 * len(req.ids) + 128)
        previous = None
        for attempt in (1, 2):
            current = self._raw(system, req.user, req.endpoint, limit)
            if previous:
                current = replace(
                    current,
                    attempts=attempt,
                    invalid_outputs=1,
                    rejected=previous.rejected,
                    prompt_tokens=current.prompt_tokens + previous.prompt_tokens,
                    output_tokens=current.output_tokens + previous.output_tokens,
                    evaluations=current.evaluations + previous.evaluations,
                    load_ms=current.load_ms + previous.load_ms,
                    latency_ms=current.latency_ms + previous.latency_ms,
                )
            try:
                reply, parsed = validate_output(
                    req, scene, current.output_json, None, "transformers"
                )
            except (ValueError, RecursionError) as exc:
                previous = replace(
                    current,
                    invalid_outputs=attempt,
                    rejected=(*current.rejected, current.output_json),
                )
                if attempt == 2:
                    self._record(previous)
                    raise ValueError("invalid unconstrained output after one retry") from exc
                system = (
                    req.system
                    + " The previous response failed validation. Return bare JSON without "
                    + "Markdown or commentary. Use exactly these ids in this order: "
                    + json.dumps(req.ids)
                    + "."
                )
                continue
            self._record(replace(current, laws=parsed.laws))
            return reply
        raise RuntimeError("unreachable decoding state")

    def propose(
        self,
        scene: Scene,
        event: Event | None,
        endpoint: str,
        *,
        annotations: Mapping[str, str] | None = None,
    ) -> Reply:
        self.last_audit = None
        req = prepare_request(
            scene, event, endpoint, self.top_m, annotations, salience=self.salience
        )
        if not self.grammar:
            return self._unconstrained(req, scene)
        model, load_ms = self._acquire(endpoint)
        start = perf_counter()
        decoded, n = model.generate(req)
        reply, audit = validate_output(
            req,
            scene,
            decoded.text,
            decoded.laws,
            "transformers",
            prompt_tokens=n,
            output_tokens=len(decoded.tokens),
            evaluations=decoded.evaluations,
            latency_ms=(perf_counter() - start) * 1000.0,
            load_ms=load_ms,
            model_name=self.models[endpoint].name,
            quantized=endpoint in self.quantize,
        )
        self._record(audit)
        return reply
