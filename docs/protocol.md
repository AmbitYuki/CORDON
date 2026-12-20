# Reproduction protocol

[Repository overview](../README.md) · [CLI](../cordon/paper/cli.py) · [Experiment design](../cordon/paper/design.py) · [Pipeline](../cordon/paper/pipeline.py) · [Metric definitions](experiments.md)

Use this guide to choose a computational budget, reproduce individual studies, and trace a plotted value back to its source. All commands assume the repository root as the working directory. The installed equivalents of `python reproduce.py` are `python -m cordon.paper` and `cordon-paper`.

## Choose the source of the results

| Goal | Command | What it reads or runs |
| --- | --- | --- |
| Inspect the full protocol | `python reproduce.py --profile paper --dry-run` | Expands the design without loading PyTorch, downloading weights, or running episodes |
| Check the pipeline locally | `python reproduce.py` | Executes the default `smoke` profile, including short training runs, calibration and rendering |
| Run the main comparison and ablations at reduced cost | `python reproduce.py --profile case` | Uses two vehicles, a deterministic language surrogate and the full 120 s episode limit |
| Rebuild figures and tables from a local run | `python reproduce.py --render-only --out runs/case` | Reads completed stages from the specified experiment directory |
| Redraw the manuscript results | `python reproduce.py --reported` | Reads the [transcribed tables](../cordon/reporting/tables/data/) and renders them in `runs/reported/` |

**Keep the two sources separate.** A reported plot reproduces manuscript aggregate values and their reported uncertainty. A simulation plot contains measurements from completed local studies. Missing local metrics remain empty. Figures 10 and 11 illustrate the worked examples in Appendix E. The output directory includes a `provenance.json` record with the source, table and figure numbers, and file list.

By default, simulations write to `runs/<profile>/`. Progress goes to standard error. Standard output carries a JSON plan or a summary with artifact paths. During an experiment, the runner reads local model files unless the command explicitly includes `--download`.

## Select a budget

The counts below are **planned evaluations**. They exclude policy training, hyperparameter selection, calibration probes and held-out coverage trials. For evidence of what has run, inspect the study manifests, episode records and [validation notes](validation.md).

| Profile | Evaluation fleet and time limit | GCBF+ / MACPO joint training steps | Calibration design | Default evaluation episodes |
| --- | --- | ---: | --- | ---: |
| `smoke` | 2 UAVs, 3 s for ordinary trials, 5 s for events, 1 s for scaling | 96 / 96 | 1 split, 50 scenes per class per partition, 2 rollouts per candidate | 149 |
| `case` | 2 UAVs, 120 s | 2,048 / 2,048 | 1 split, 100 scenes per class per partition, 5 rollouts per candidate | 66 |
| `pilot` | Table 3 fleet sizes, 120 s, one episode each for seeds 7 and 19 per cell | 2,048 / 2,048 | 2 splits, 100 scenes per class per partition, 5 rollouts per candidate | 298 |
| `paper` | Table 3 fleet sizes, 120 s, 5 seed groups of 40 episodes per cell | 2,000,000 / 10,000,000 plus search | 5 splits, 200 scenes per class per partition, 10 rollouts per candidate | 31,600 |

A split contains two independently generated partitions, one for fitting and one for held-out evaluation. The paper budget therefore uses $5 \times 2 \times 6 \times 200 = 12{,}000$ calibration and evaluation scenes per distinct model configuration. The default backbone sweep includes three Qwen configurations. The scale study always uses fleets of 4, 8, 12, 16 and 24 UAVs.

- `smoke` tests the software interfaces. The short flights often end before the first encounter, and the training segments contain only 16 transitions each. Its success rates cannot establish comparative performance.
- `case` runs 48 main trials and 18 ablation trials by default. Both `case` and `smoke` start from [quick.toml](../configs/quick.toml) and override the planning and connectivity-check strides to 5 and 20 control ticks, respectively.
- `pilot` uses the same short prediction horizon with strides of 2 and 10. All three reduced profiles default to the deterministic surrogate. The 36-trial [standalone pilot design](../configs/studies/pilot.toml) is a separate experiment.
- `paper` uses [qwen.toml](../configs/qwen.toml) with the full controller settings and requires a Transformers backend. A custom `--config` changes the base configuration. The selected profile still determines the study matrix, training budget and split sizes.

## Run selected stages

Pass space-separated stage names to `--stages`. The pipeline resolves dependencies before execution. For example, the following sequence builds the `case` results incrementally in a single directory.

```bash
python reproduce.py --profile paper --dry-run
python reproduce.py --profile case --stages train calibration
python reproduce.py --profile case --stages main
python reproduce.py --profile case --stages ablation
python reproduce.py --render-only --out runs/case
```

| Stage | Design | `paper` episodes | Outputs |
| --- | --- | ---: | --- |
| `train` | GCBF+ and MACPO, with separate validation layouts during search | Counted in joint steps | Policy weights, settings, losses and selection records |
| `calibration` | Fit and evaluate each entity class on disjoint data | Counted in probes | Table 8, coverage in Table 14 and Figure 4 |
| `main` | Six scenarios × eight methods | 9,600 | Tables 4–5 and Figures 1 and 6 |
| `ablation` | S6, full system and 17 variants | 3,600 | Table 6 and Figure 2 |
| `faults` | S6, seven methods × six fault conditions | 8,400 | Table 9 and Figure 7 |
| `events` | S6, five methods × nominal and outage conditions | 2,000 | Tables 7 and 11 and Figure 3 |
| `scale` | S6, five fleet sizes × three methods | 3,000 | Table 12 and Figure 5 |
| `sensitivity` | S6, four values of $\alpha$ × four values of $\epsilon$ | 3,200 | Success and path inefficiency in Table 14 and Figure 9 |
| `backbones` | CORDON, SemFilter-LLM and an unconstrained decoding diagnostic per model configuration | 600 per configuration | Table 13 and Figure 8 |

`main` requests both `train` and `calibration`. The other closed-loop studies request calibration and can run without fitting the learned policies. The backbone stage handles calibration for its own model list. A train-only invocation returns the checkpoint location. Other invocations refresh the available tables and figures.

`--stages all` selects the profile defaults. For `case` this includes only training, calibration, the main comparison and ablations. The other reduced profiles omit the backbone sweep unless explicitly requested. To inspect an exact subset before running it, append `--dry-run` to the study command.

## Run local language models

Install the project and a PyTorch build appropriate for your hardware. The quantization extra supplies the dependency used by the quantized model roles. Check local storage and available device memory before downloading snapshots.

```bash
python -m pip install -e ".[all,quantization]"
python reproduce.py --qwen-demo --download
```

The [demo](../cordon/paper/demo.py) probes four roles using a shared [Qwen2.5-0.5B model](../configs/qwen_cpu.toml), then simulates one vehicle for 2 s in S3 with seed 7 and verifies the recorded actions. Inspect `runs/qwen-demo/probe.json`, `flight/replay.html` and `flight/verification.json` under the demo directory. The demo checks the inference and control interfaces using the fixed Table 8 coefficients. The study pipeline fits its own coefficients. To try the CPU BF16 model, use `python reproduce.py --qwen-demo --config configs/qwen_15_cpu.toml --out runs/qwen-demo-15 --download`.

For full studies, `--device` sets the device for training and evaluating the learned control policies. The language model uses `device_map` in its TOML file. Real model inference runs in a single process. Surrogate studies can use `--workers 2` or more at the cost of per-process solver and policy memory. Omit `--download` when the selected snapshots are already available locally.

```bash
python reproduce.py --profile paper --stages main ablation --download
python reproduce.py --profile paper --stages faults events scale sensitivity
python reproduce.py --profile paper --stages backbones --backbones qwen_7b qwen_14b qwen --download
```

The Table 13 design also supports two Llama configurations. With access to those weights, selecting all five configurations raises the full budget to **32,800 episodes**. The model hub client reads its local authentication state. Keep credentials out of project files.

```bash
python reproduce.py --profile paper --backbones qwen_7b qwen_14b qwen llama_8b llama_70b --dry-run
python reproduce.py --profile paper --backbones qwen_7b qwen_14b qwen llama_8b llama_70b --download
```

Each backbone entry resolves its own TOML and calibration. If a requested model matches the loaded base model configuration, the pipeline reuses its backend and calibration summary and records the origin. Otherwise it releases the previous backend before loading the next configuration. Model roles share weights when their resolved path and precision settings match. Overriding the base model with `--config configs/qwen_cpu.toml` leaves the backbone list intact. Select `--qwen-demo` for a single small-model check. See the [Qwen inference guide](qwen.md) for the role mappings and local directory layout.

## Reconstruct the estimates

### Fitting and evaluation splits

The first calibration and held-out seeds are 30001 and 30002. Each subsequent pair increments both seeds by two. Under `splits/split_01/` and its siblings, the pipeline records the 21-bin magnitude distribution, candidate search trace and labels for each sample. The [calibration guide](calibration.md) describes the simplified encounter model used to produce those labels.

Table 8 averages the splits with equal weight. Closed-loop evaluation uses factors fitted on the first calibration partition, without selecting a split on its held-out score. The sensitivity grid recomputes the reference quantile for each $\epsilon$ and fits the finite-sample quantile for each $\alpha$ on that same first calibration set. Held-out coverage aggregates across the available splits.

| Parameter | Values | Example output |
| --- | --- | --- |
| $\alpha$ | 0.20, 0.10, 0.05, 0.02 | `sensitivity/a02_e05/` uses $\alpha=0.02$ |
| $\epsilon$ | 0.30, 0.20, 0.10, 0.05 | The same directory uses $\epsilon=0.05$ |

### Outcomes and uncertainty

Success and collision rates use all episodes. Time to goal and path inefficiency use successful episodes only. The study first averages defined observations within a seed group, then reports the equally weighted mean and sample standard deviation across groups. A single contributing group has no reported standard deviation. Table 13 estimates invalid-output rates by counting generation attempts within each seed group, including retries in the unconstrained decoding diagnostic.

The paired analysis matches scenario, fleet size, fault, backend, seed group and episode seed. It resamples complete episode pairs 10,000 times at the paper budget. Metrics defined only for successful missions use the intersection of successful episodes. Report the number of complete pairs alongside the difference. The tests apply no multiple-comparison correction. The single-seed examples disable bootstrap inference. See [experiment statistics](experiments.md) for the sign convention and exact estimators.

### Events and timing

Tables 7 and 11 use the four scene-triggered event classes from nominal trials and `link_loss` from outage trials. Events arise during flight, so their sample counts can differ across methods. An unobserved class has no estimate. Event clearance is the **minimum clearance anywhere in the fleet** over the three simulated seconds after the trigger, truncated at episode termination. Endpoint shares use CORDON events within each class and seed group as the denominator. An event without a dispatched model counts in the hedge category.

Protection and model-response delays follow the discrete-event clock. `plan_ms` and `filter_ms` use a monotonic wall clock, normalized by the actual number of plans and filter applications. For a learned policy, the joint inference time is divided by the number of agent steps. `mean_inference_ms` records measured language-model call time when available. Report wall-clock timings and simulated service delays separately.

## Resume and audit a run

Repeat the original command to resume. Training restarts from saved policy updates, calibration reuses completed classes and splits, and evaluation reuses individual episode records. Changing the model, simulation, training protocol or numerical implementation can invalidate the recorded fingerprints. Use a fresh `--out` for changed conditions. The distributed examples retain numerical records, logs and summaries. Training binaries are omitted from the repository.

| Relative path | Purpose |
| --- | --- |
| `run.json`, `last_plan.json` | Fixed profile and configuration fingerprint, followed by the stages and trial counts requested most recently |
| `weights.json`, `last_inference.json` | Model preflight results and actual inference counters from the current process, excluding earlier calls recovered from cached results |
| `checkpoints/` | [Training state](learned.md), loss logs and settings, plus `search/` when enabled |
| `splits/` | Per-class checkpoints, raw labels, fitted factors, held-out coverage and risk grid |
| `<stage>/manifest.json`, `<stage>/trials/` | Study identity and one independent result record per trial |
| `episodes.csv`, `summary.json`, `comparisons.csv` | Study-level episode records, grouped estimates and paired differences |
| `tables/`, `figures/`, `provenance.json`, `index.html` | Editable CSV, Markdown and LaTeX tables, PNG and PDF figures, source inventory and offline gallery |

The verification scripts work from the distributed files without downloading model weights. The first checks the packaged study summaries and provenance against episode records. The second checks the earlier trajectory and annotation archives.

```bash
python scripts/verify_bundle.py
python scripts/verify_artifacts.py
python -m pytest -q
```

The offline edition packages the overview, technical guides, an interactive flight replay, and selected source and data previews in a single HTML file. Equations use MathML. If Graphviz’s `dot` executable is available during export, the six flowcharts are embedded as SVGs. Without it, the exporter preserves the Mermaid source. GitHub renders the original diagrams directly.

```bash
python -m pip install -e ".[docs]"
python scripts/export_readme.py --out runs/README.html
```
