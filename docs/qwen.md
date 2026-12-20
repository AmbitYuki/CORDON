# Run CORDON with local Qwen2.5 checkpoints

[Language interface](language.md) · [Baseline contracts](llm_baselines.md) · [Experiment protocol](protocol.md) · [Calibration](calibration.md)

Start with a small CPU checkpoint to verify the data path. For the model assignments used in the paper, see [Model roles and hardware](#model-roles-and-hardware). The repository includes recorded inference results and the code to regenerate them. Obtain the model weights separately under the terms of each model card.

The inference backend reads local safetensors files. Only the explicit download command or a study launched with `--download` requests model files from the Hub. Missing files, incompatible weights and unavailable quantization dependencies raise errors. The backend never silently switches to a surrogate.

## A first CPU run

Run commands from the repository root. The [0.5B CPU profile](../configs/qwen_cpu.toml) maps all four logical endpoints to a single Qwen2.5-0.5B-Instruct checkpoint. The download is approximately 1 GB. FP32 parameters alone occupy about 2 GB. The backend shares the loaded weights while keeping each request's context separate.

```bash
python -m pip install -e '.[models]'
python -m cordon.language.models download --config configs/qwen_cpu.toml
python -m cordon.language.models check --config configs/qwen_cpu.toml
python -m cordon.language.models probe --config configs/qwen_cpu.toml --out runs/qwen/cpu-probe.json
```

The [probe scene](../cordon/language/models.py) places a vehicle and an approaching intruder 2.5 m apart. The intruder's radius is 0.5 m and the closing speed is 2 m/s, giving 1 s to contact. The deliberative endpoint produces a fleet response. The remote and onboard endpoints each produce a single reflex record. The `local` endpoint receives a separate two-choice prompt to exercise free generation. Its probe preserves any malformed text and reports `valid=false` if the answer fails that check.

To inspect the complete scene-to-matrix transformation and run a short simulation, use the same checkpoint.

```bash
python -m cordon inspect --config configs/qwen_cpu.toml --scenario S6 --seed 7 \
  --out runs/qwen/scene.json
python -m cordon episode --config configs/qwen_cpu.toml --scenario S6 --seed 7 \
  --seconds 2 --out runs/qwen/episode
python -m cordon verify runs/qwen/episode
```

Two seconds of simulation exercise dispatch, model loading and replay. Use the [study protocol](protocol.md) for estimates of mission performance. A CPU run can take much longer than its simulated duration.

## Recorded inference and replay

The two CPU probes used PyTorch 2.8.0 and Transformers 4.57.3. The 0.5B model ran in FP32, and the 1.5B model ran in BF16. Both returned `CLIMB` and a magnitude of 3.0 for the same onboard reflex prompt. The probability of that magnitude was **90.3%** for 0.5B and **49.2%** for 1.5B. The selected record alone conceals this difference. Model size and precision both vary in this comparison.

![Probability mass at each of 21 magnitudes for the identical onboard prompt with Qwen2.5 0.5B and 1.5B](assets/qwen_probe.png)

| Saved probe | Role | Prompt tokens | Output tokens | Scoring calls or greedy steps | Selected output |
| --- | --- | ---: | ---: | ---: | --- |
| [0.5B FP32](../examples/inference/qwen05.json) | Deliberative | 286 | 68 | 12 | `I0`, magnitude 1.0 |
| [0.5B FP32](../examples/inference/qwen05.json) | Remote or onboard | 286 | 49 | 10 | `CLIMB`, magnitude 3.0 |
| [0.5B FP32](../examples/inference/qwen05.json) | Local free generation | 48 | 7 | 7 | `{"action":"HOLD"}` |
| [1.5B BF16](../examples/inference/qwen15.json) | Onboard | 286 | 49 | 10 | `CLIMB`, magnitude 3.0 |

Rebuild the plot from the checked-in records without loading a model. The [plotting script](../scripts/probe_figure.py) checks the two prompts for equality and verifies the length, nonnegativity and normalization of each probability vector.

```bash
python scripts/probe_figure.py --out runs/qwen/probe.png
```

To regenerate the second probe, use the [1.5B CPU profile](../configs/qwen_15_cpu.toml) on a CPU with suitable BF16 support.

```bash
python -m cordon.language.models download --config configs/qwen_15_cpu.toml --endpoint onboard
python -m cordon.language.models probe --config configs/qwen_15_cpu.toml \
  --endpoint onboard --out runs/qwen/onboard-bf16.json
```

### Exercise all six control paths

[check_language_paths.py](../scripts/check_language_paths.py) runs one vehicle in S3 for 3.3 simulated seconds with seed 7. It tests four language baselines, CORDON and the unconstrained ablation, then re-integrates recorded controls. The script reuses the backend across methods. Each method has a separate episode and log.

```bash
python scripts/check_language_paths.py --config configs/qwen_cpu.toml --out runs/qwen/paths
python scripts/check_language_paths.py --config configs/qwen_15_cpu.toml --out runs/qwen/paths15
```

Compare [0.5B results](../examples/inference/paths/summary.csv) with [1.5B results](../examples/inference/paths15/summary.csv). All twelve replay checks reported zero maximum position error. Both models returned accepted constrained CORDON records. Both also exhausted the one allowed retry in `no_grammar`. The [baseline analysis](llm_baselines.md#inspect-the-recorded-decisions) explains the accepted and rejected proposals in the other four methods.

A completed job can contain two invalid generations. The CSV counts completed and accepted **jobs** separately from invalid **attempts**. Replay checks numerical consistency even when the parser rejects a response. These short runs provide no estimate of success rate or large-model performance.

## Model roles and hardware

[The standard configuration](../configs/qwen.toml) follows Section 3 and Appendix B. The first five rows cover the deliberative and remote-reflex pairs from Table 13. The remaining roles stay fixed across those rows. All Qwen entries refer to Qwen2.5-Instruct. All Llama entries refer to Llama 3.1 Instruct.

| Profile | Deliberative | Remote reflex | Onboard reflex | LLM2Swarm* local |
| --- | --- | --- | --- | --- |
| [qwen.toml](../configs/qwen.toml) | [Qwen 32B](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct) | [Qwen 7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | [Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) NF4 | [Qwen 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) NF4 |
| [qwen_14b.toml](../configs/qwen_14b.toml) | [Qwen 14B](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) | Qwen 3B | Qwen 1.5B NF4 | Qwen 3B NF4 |
| [qwen_7b.toml](../configs/qwen_7b.toml) | Qwen 7B | Qwen 1.5B | Qwen 1.5B NF4 | Qwen 3B NF4 |
| [llama_8b.toml](../configs/llama_8b.toml) | [Llama 8B](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Llama 8B | Qwen 1.5B NF4 | Qwen 3B NF4 |
| [llama_70b.toml](../configs/llama_70b.toml) | [Llama 70B](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct) | Llama 8B | Qwen 1.5B NF4 | Qwen 3B NF4 |
| [qwen_cpu.toml](../configs/qwen_cpu.toml) | Qwen 0.5B FP32 | Qwen 0.5B FP32 | Qwen 0.5B FP32 | Qwen 0.5B FP32 |
| [qwen_15_cpu.toml](../configs/qwen_15_cpu.toml) | Qwen 1.5B BF16 | Qwen 1.5B BF16 | Qwen 1.5B BF16 | Qwen 1.5B BF16 |

Endpoints are logical scheduling roles. One process hosts the models. The simulator represents remote queuing, communication delays and outages. Use a single study worker with real weights. For gated Llama repositories, obtain access and authenticate locally with Hugging Face before downloading.

The paper specifies 4-bit precision for the onboard and local baseline models. This implementation uses bitsandbytes NF4 with double quantization. The included CPU records cover only unquantized checkpoints. They leave the larger model combinations, accelerator placement and 4-bit performance unverified.

**Budget memory before downloading the standard profile.** At two bytes per parameter, the 32B and 7B models alone require roughly 78 GB. Allow additional memory for the smaller models, tokenizer state, key/value caches, workspaces and quantization metadata. The download can exceed 85 GB. Quantization runs at load time, so disk storage still includes the original weights.

```bash
python -m pip install -e '.[models,quantization]'
python -m cordon.language.models download --config configs/qwen.toml
python -m cordon.language.models check --config configs/qwen.toml --out runs/qwen/inventory.json
python -m cordon.language.models probe --config configs/qwen.toml --out runs/qwen/probe.json
```

Add `--endpoint remote` to each command to restrict the run to one role. Repeat `--endpoint` to select several. To test an existing directory independently of the other checkpoints, override a single endpoint with `--path`. This example inherits CPU and FP32 placement from the chosen profile.

```bash
python -m cordon.language.models probe --config configs/qwen_cpu.toml \
  --endpoint remote --path ./weights/Qwen2.5-1.5B-Instruct \
  --out runs/qwen/reflex-fp32.json
```

| TOML setting | Effect |
| --- | --- |
| `model.models` | Maps `deliberative`, `remote`, `onboard` and optionally `local` to directories relative to the working directory or absolute paths. |
| `model.device_map` | Uses `auto` by default. A device such as `cpu` or `cuda:0` can be selected explicitly. Transformers and Accelerate handle placement. |
| `model.dtype` | Accepts `auto`, `float32`, `float16` or `bfloat16`. FP32 is the simplest CPU check. |
| `model.quantize` | Lists roles that use NF4. An empty array disables quantization. Sharing a directory between a quantized and a full-precision role loads two copies. |
| `model.top_m` | Defaults to eight global entities. Reflex requests retain up to three. |
| `model.grammar` and `model.salience` | Both default to true. The corresponding ablation variants switch each option independently. |

## Checkpoint provenance and offline validation

The [download manager](../cordon/language/weights.py) maps recognized directory names to approved Hub repositories. It resolves one immutable revision per model and downloads the tokenizer, configuration, weight shards and available license files into a sibling staging directory. It checks the snapshot before moving it to its final path and records the repository and commit in `.cordon-source.json`. It refuses to overwrite an existing directory of unknown origin. Manually prepared snapshots can go directly through `check` and `probe`.

Pin one distinct checkpoint per invocation. The following commands select the exact [0.5B revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) and [1.5B revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) used in the saved probes. If another version already occupies a destination, select a fresh parent directory in the profile.

```bash
python -m cordon.language.models download --config configs/qwen_cpu.toml \
  --endpoint deliberative --revision 7ae557604adf67be50417f59c2c2f167def9a775
python -m cordon.language.models download --config configs/qwen_15_cpu.toml \
  --endpoint onboard --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
HF_HUB_OFFLINE=1 python -m cordon.language.models check --config configs/qwen_cpu.toml
```

- **`check`** reads the architecture, shard index, safetensors headers and tensor names. It loads the tokenizer locally, checks vocabulary size, applies the chat template and tests a JSON round trip. This metadata check does not hash each weight byte. Device and precision describe the requested configuration.
- **`probe`** loads the model and runs generation, exercising device placement, precision and the tokenizer under actual inference. Missing or mismatched model parameters fail the load.
- **Manual transfers** must include `config.json`, `tokenizer_config.json`, tokenizer vocabulary and template, and complete weights. A sharded checkpoint requires `model.safetensors.index.json` and every referenced file. Git LFS pointers alone are insufficient.

The loader sets `local_files_only=True` and `trust_remote_code=False` for models and tokenizers, and `use_safetensors=True` for model weights. See the [Hub download guide](https://huggingface.co/docs/huggingface_hub/guides/download) and [bitsandbytes integration guide](https://huggingface.co/docs/transformers/v4.57.3/en/quantization/bitsandbytes) for dependency details.

## Generation and ablations

```mermaid
flowchart TD
    A["Scene and event"] --> B{"Task"}
    B --> C["Fleet request"]
    B --> D["Local reflex request"]
    C --> E["Chat template"]
    D --> E
    E --> F{"Grammar enabled?"}
    F -->|Yes| G["Score legal token branches"]
    G --> H["Buffer and 21 probabilities"]
    F -->|No| I["Greedy continuation"]
    I --> J{"Valid record?"}
    J -->|First failure| K["Add corrective instruction"]
    K --> I
    J -->|Second failure| L["Record rejection"]
    J -->|Yes| M["Buffer and point mass"]
    H --> N["Quantile and class factor"]
    M --> N
    N --> O["Geometry and control"]
```

The [constrained decoder](../cordon/language/decoder.py) inserts fixed syntax and IDs and scores only branching prefixes. Each request starts with a new key/value cache. The scorer crops the cache to the shared prefix of sibling paths and verifies the resulting length. Repeating a prediction replays at least the last token. If cropping fails or a sliding window has discarded required states, the scorer recomputes the prefix. Supported models receive `logits_to_keep=1` to avoid retaining full-vocabulary logits for every input position. The [language guide](language.md) derives the resulting value probabilities.

The raw `complete_json` path uses one beam, disables sampling and returns only the continuation. Its name describes the requested format. The caller must validate the returned text. The [four baseline parsers](llm_baselines.md) apply their own schemas.

```python
from cordon.config import load_config
from cordon.language.models import example_scene

backend = load_config("configs/qwen_cpu.toml").model.build()
backend.preflight()
scene, event = example_scene()
reply = backend.propose(scene, event, "remote")
record = backend.last_audit.as_dict()
print(reply.action, record["laws"]["I0"])
raw = backend.complete_json(
    'Select a move. Return only {"action":"HOLD"} or {"action":"YIELD"}.',
    '{"id":"U0","intruder_ttc":1.0}',
    endpoint="local",
    max_new_tokens=32,
)
print(raw, backend.metrics())
```

Run each ablation in a separate output folder.

```bash
python -m cordon episode --config configs/qwen_cpu.toml --variant no_grammar \
  --scenario S6 --seed 7 --seconds 2 --out runs/qwen/no-grammar
python -m cordon episode --config configs/qwen_cpu.toml --variant no_salience \
  --scenario S6 --seed 7 --seconds 2 --out runs/qwen/no-salience
```

- **`no_grammar`** uses greedy generation for CORDON requests. The validator checks JSON, slot values and retained entity order after discarding unknown IDs. On failure the backend adds a corrective instruction and attempts one more generation. A second failure raises `ValueError` and the runtime discards the reply. Valid magnitudes carry point masses, so this ablation also removes distributional information. The surrogate produces valid records and point masses without injecting synthetic syntax errors.
- **`no_salience`** serializes all eligible global entities in observation order. It preserves TTC, numerical rounding and compact local reflex prompts. The runtime scales simulated global service costs when the number of records exceeds the original budget.

The paper's Table 8 factors provide a fixed reference. Refit factors on an independent [calibration split](calibration.md) before estimating coverage for a new backbone, precision or prompt.

## Read an inference audit

| Fields | Interpretation |
| --- | --- |
| `model_name`, `quantized`, `endpoint` | Checkpoint directory name, 4-bit status and logical role |
| `system`, `scene_json`, `output_json` | Final attempt's instruction, input and raw output |
| `laws` | Per-entity probability vectors ordered from 1.0 to 3.0 |
| `attempts`, `invalid_outputs`, `rejected` | Generations, failed attempts and rejected text for a CORDON request. Raw baseline validation is logged separately in the episode. |
| `prompt_tokens`, `output_tokens` | Counts summed across attempts. Constrained output includes fixed syntax tokens. |
| `evaluations` | Model scoring calls for constrained decoding or greedy decoding steps for raw generation |
| `load_ms`, `latency_ms` | Local loading and generation time. Reusing an already loaded model gives zero loading time. |

`backend.last_audit` holds the latest request. `backend.metrics()` aggregates calls, attempts, tokens and timings by endpoint over the backend instance. Simulation deadlines follow a separate virtual clock. For a hardware comparison, report the device, workload, warm-up and number of repetitions. Review prompt text and local paths before publishing additional traces.

## Regression tests

```bash
python -m pip install -e '.[models,test]'
python -m pytest -q tests/test_qwen_backend.py tests/test_qwen_integration.py \
  tests/test_language.py tests/test_language_transformers.py
```

The integration fixture creates a randomly initialized, single-layer `Qwen2ForCausalLM`, a byte-level BPE tokenizer and several temporary safetensors shards. It checks cached scores against independent full-prefix evaluations, retry behavior, continuation slicing, damaged shards and mocked revision-pinned downloads. Use the pretrained probes above for model-dependent behavior.
