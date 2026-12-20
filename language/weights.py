"""Local checkpoint validation and explicit, commit-pinned model downloads."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
import json
from pathlib import Path
import re

from .request import ENDPOINTS

MODEL_ENDPOINTS = (*ENDPOINTS, "local")
QWEN_SIZES = ("0.5", "1.5", "3", "7", "14", "32")
REPOSITORIES = {
    **{f"Qwen2.5-{size}B-Instruct": f"Qwen/Qwen2.5-{size}B-Instruct" for size in QWEN_SIZES},
    **{
        f"{prefix}Llama-3.1-{size}B-Instruct": f"meta-llama/Llama-3.1-{size}B-Instruct"
        for prefix in ("", "Meta-")
        for size in ("8", "70")
    },
}
FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
    "chat_template.jinja",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*-of-*.safetensors",
    "LICENSE",
    "LICENSE.txt",
)
RECEIPT = ".cordon-source.json"


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"unreadable checkpoint metadata {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object at {path}")
    return data


def select_models(
    models: Mapping[str, str | Path], endpoints: Iterable[str] | None = None
) -> dict[str, Path]:
    names = tuple(models) if endpoints is None else tuple(endpoints)
    if not names:
        raise ValueError("no model endpoints selected")
    if unknown := (set(models) | set(names)) - set(MODEL_ENDPOINTS):
        raise ValueError(f"unknown model endpoints: {sorted(unknown)}")
    if missing := set(names) - set(models):
        raise ValueError(f"no model configured for {sorted(missing)}")
    return {name: Path(models[name]).expanduser().absolute() for name in names}


def _shards(folder: Path) -> dict[str, set[str]]:
    index = folder / "model.safetensors.index.json"
    flat = folder / "model.safetensors"
    if not index.is_file():
        if not flat.is_file():
            raise FileNotFoundError(f"missing safetensors weights or shard index in {folder}")
        return {flat.name: set()}
    if flat.exists():
        raise ValueError(f"ambiguous weights: index and single model coexist in {folder}")
    weight_map = _read(index).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"missing weight_map in {index}")
    parts = defaultdict(set)
    for tensor, shard in weight_map.items():
        if not isinstance(shard, str) or not re.fullmatch(r"[\w.-]+\.safetensors", shard):
            raise ValueError(f"unsafe shard filename in {index}")
        parts[shard].add(tensor)
    return dict(parts)


def _check_weights(folder: Path) -> dict:
    try:
        from safetensors import safe_open, SafetensorError
    except ImportError as exc:
        raise RuntimeError("install the optional 'models' dependencies") from exc
    shards = _shards(folder)
    size = 0
    keys: set[str] = set()
    for name, expected in sorted(shards.items()):
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"missing weight shard {path}")
        try:
            with safe_open(str(path), framework="np") as reader:
                actual = set(reader.keys())
        except SafetensorError as exc:
            raise ValueError(f"invalid or incomplete safetensors file {path}") from exc
        if not actual or (expected and actual != expected) or keys.intersection(actual):
            raise ValueError(f"tensor names do not match the shard index in {path}")
        keys.update(actual)
        size += path.stat().st_size
    return {"weight_bytes": size, "shards": len(shards), "tensors": len(keys)}


def _check_tokenizer(folder: Path) -> dict:
    if not (folder / "tokenizer_config.json").is_file():
        raise FileNotFoundError(f"missing tokenizer_config.json in {folder}")
    if not (
        (folder / "tokenizer.json").is_file()
        or (folder / "tokenizer.model").is_file()
        or ((folder / "vocab.json").is_file() and (folder / "merges.txt").is_file())
    ):
        raise FileNotFoundError(f"missing tokenizer vocabulary in {folder}")
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("install the optional 'models' dependencies") from exc
    tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    if not tok.chat_template:
        raise ValueError(f"missing instruction chat template in {folder}")
    messages = [{"role": "system", "content": "Return JSON."}, {"role": "user", "content": "{}"}]
    if not tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True):
        raise ValueError(f"empty chat prompt in {folder}")
    sample = '{"mag":1.2,"mode":"soft"}'
    ids = tok.encode(sample, add_special_tokens=False)
    if tok.decode(ids, clean_up_tokenization_spaces=False) != sample:
        raise ValueError(f"tokenizer cannot round-trip the response grammar in {folder}")
    return {"tokenizer": type(tok).__name__, "vocabulary": len(tok)}


def inspect_checkpoint(path: str | Path) -> dict:
    """Check metadata, all shard headers and the chat template without loading tensors."""
    folder = Path(path).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"local model directory does not exist: {folder}")
    config = _read(folder / "config.json")
    if config.get("model_type") not in {"qwen2", "llama"}:
        raise ValueError(f"expected Qwen2 or Llama architecture in {folder}")
    info = _check_weights(folder)
    info.update(_check_tokenizer(folder))
    if info["vocabulary"] > int(config["vocab_size"]):
        raise ValueError(f"tokenizer exceeds model vocabulary in {folder}")
    src = folder / RECEIPT
    receipt = _read(src) if src.exists() else {}
    return {
        "model": folder.name,
        "architecture": config["model_type"],
        "context": config.get("max_position_embeddings"),
        "repository": receipt.get("repository"),
        "revision": receipt.get("revision"),
        **info,
    }


def preflight_models(
    models: Mapping[str, str | Path], endpoints: Iterable[str] | None = None
) -> dict[str, dict]:
    paths = select_models(models, endpoints)
    checked: dict[Path, dict] = {}
    failures: dict[Path, str] = {}
    for path in dict.fromkeys(p.resolve() for p in paths.values()):
        try:
            checked[path] = inspect_checkpoint(path)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            failures[path] = str(exc)
    if failures:
        detail = "\n".join(
            f"{key}: {failures[path.resolve()]}"
            for key, path in paths.items()
            if path.resolve() in failures
        )
        raise RuntimeError(f"checkpoint preflight failed:\n{detail}")
    return {key: dict(checked[path.resolve()]) for key, path in paths.items()}


def _download(path: Path, revision: str | None) -> dict:
    repo = REPOSITORIES.get(path.name)
    if not repo:
        raise ValueError(f"no approved Hub repository for {path.name!r}")
    if path.is_symlink():
        raise ValueError(f"refusing to write through a model directory symlink: {path}")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        info = inspect_checkpoint(path)
        if info["repository"] != repo or (revision and info["revision"] != revision):
            raise FileExistsError(f"{path} already exists. Use 'check' or select a new directory")
        return info
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise RuntimeError("install the optional 'models' dependencies") from exc
    sha = HfApi().model_info(repo_id=repo, revision=revision).sha
    if not sha or not re.fullmatch("[a-fA-F0-9]{40}", sha):
        raise ValueError(f"Hub did not return an immutable commit for {repo}")
    stage = path.with_name(f".{path.name}.{sha}.partial")
    if stage.is_symlink():
        raise ValueError(f"unsafe download staging directory {stage}")
    stage.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo,
        revision=sha,
        local_dir=str(stage),
        allow_patterns=list(FILES),
        max_workers=4,
    )
    info = inspect_checkpoint(stage)
    receipt = {"repository": repo, "revision": sha}
    (stage / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if path.exists():
        path.rmdir()
    stage.rename(path)
    return {**info, **receipt, "model": path.name}


def download_models(
    models: Mapping[str, str | Path], revision: str | None = None
) -> dict[str, dict]:
    """Fetch each distinct, allowlisted checkpoint with no automatic download at inference."""
    paths = select_models(models)
    if revision is not None and len(set(paths.values())) != 1:
        raise ValueError("pin one checkpoint per invocation with --endpoint and --revision")
    results = {path: _download(path, revision) for path in dict.fromkeys(paths.values())}
    return {key: dict(results[path]) for key, path in paths.items()}
