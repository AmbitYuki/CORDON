# CORDON

**Language-Authored Semantic Buffers and Parallel Cognition for Safe LLM-Supervised UAV Swarms**

[Quick start](#quick-start) · [Method](#method) · [Experiments](#experiments) · [Qwen inference](#qwen-inference) · [Results](#results) · [Documentation](docs/README.md)

CORDON lets a language model specify **what to protect, how much space to reserve, and for how long**. While the model processes a scene, an analytic response can protect the fleet. Every 50 ms of simulated time, the controller updates the geometry and checks the proposed acceleration against physical constraints.

This repository is an **independent research reproduction** of the anonymous CORDON manuscript. It includes a 3D simulator, seven baselines, seventeen ablations, local model inference, and scripts for all eleven figures and fourteen tables. The [validation record](docs/validation.md) separates manuscript results, surrogate simulations, and runs with pretrained weights.

![Eight recorded flight paths through two gates, synchronized with the times at which each aircraft crossed them](docs/assets/flight.svg)

*An archived S6 simulation with the language surrogate.* All eight vehicles follow nearly the same path between the gates. The timing panel shows how they share that space. Each line connects the first recorded passage through G1 to the first through G2. [Open the flight record](examples/results/full/summary.json) · [Inspect the replay](examples/results/full/replay.html) · [Rebuild the graphic](scripts/flight_overview.py)

## Quick start

Use Python 3.11 or newer. Run the commands from the repository root. On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[all]"
python reproduce.py
```

Open **`runs/smoke/index.html`** in a browser. This CPU check trains two small policies, calibrates the surrogate, and runs 149 short episodes. The time limits deliberately truncate the flights. Use the `case` profile for missions with a 120 s limit.

| Task | Command | Output |
|---|---|---|
| Redraw the manuscript figures and tables | `python reproduce.py --reported` | `runs/reported/index.html` |
| Run the main comparison and ablations on two UAVs | `python reproduce.py --profile case` | `runs/case/index.html` |
| Run only the main comparison | `python reproduce.py --profile case --stages main` | `runs/case/main/episodes.csv` |
| Run only the ablations | `python reproduce.py --profile case --stages ablation` | `runs/case/ablation/episodes.csv` |
| Test a pretrained Qwen checkpoint on CPU | `python reproduce.py --qwen-demo --download` | `runs/qwen-demo/flight/replay.html` |
| Inspect the full evaluation design | `python reproduce.py --profile paper --dry-run` | JSON plan on standard output |
| Rebuild a local report from completed stages | `python reproduce.py --render-only --out runs/case` | `runs/case/index.html` |

For a minimal installation, `python -m pip install -e .` is sufficient for the simulator, replay verification, and manuscript redraws. The `all` extra adds the learning, inference, and test dependencies. The [environment files](requirements-tested.txt) and [model package versions](requirements-models-tested.txt) document the tested CPU setup.

## Method

![Parallel deliberation, event response and analytic protection feed a 20 Hz controller with an independent physical safety filter](docs/assets/architecture.svg)

1. **Describe the scene.** Rank entities by salience, including estimated time to contact. A periodic request covers the fleet. A local request targets the object that triggered an event.
2. **Decode a distribution.** The constrained decoder scores valid token branches for a buffer record. It retains the probability mass over 21 magnitude levels, even when several tokens encode one level.
3. **Calibrate and compile.** Select a risk quantile, apply a class-specific split-conformal factor, and bound the geometry between the physical floor and the configured cap. Each active record follows the latest entity estimate until it expires.
4. **Plan and filter.** Model predictive control (MPC) uses the compiled buffers. A separate high-order control barrier function (HOCBF) filter checks the proposed acceleration against the physical floor.

The distinction between a model response and an active protection matters. An analytic hedge can take effect before a model reply arrives. The [event log](examples/results/full/event_details.csv) records both times and the control tick that first reads the directive.

![Appendix E worked example showing a magnitude distribution, the selected quantile, and the compiled ellipsoid](examples/reported/figures/fig10.png)

*Appendix E, illustrative calculation.* The mode is 1.7 and the 90th percentile is 1.9. Multiplying by the intruder factor of 1.19 gives 2.261 before the axis limits apply. Run `python -m cordon audit` to inspect the calculation and both matrix inequalities.

[Manuscript-to-code map](docs/architecture.md) · [Calibration](docs/calibration.md) · [Geometry](docs/geometry.md) · [Scheduling](docs/cognition.md) · [Control](docs/control.md)

## Experiments

The six [scenario families](docs/world.md) cover static obstacles, ground traffic, an approaching intruder, ring gates, gusts, and a mixed environment. Methods share initial conditions, mission goals, and evaluation seeds. The policies and prompts are adaptations to this simulator. Their implementation choices are documented alongside the manuscript settings.

| Method | Variant | Decision interface |
|---|---|---|
| MPC-CBF | `mpc_cbf` | Fixed class margins, MPC, and a physical barrier filter |
| GCBF+ | `gcbf_plus` | Graph-based barrier learning and an acceleration policy |
| MACPO | `macpo` | Multi-agent constrained policy optimization with a cost budget |
| LLM-Waypoints | `llm_waypoints` | A waypoint program for each vehicle |
| SemFilter-LLM | `semfilter_llm` | Isotropic margins for selected entities |
| UAVGENT* | `uavgent` | Fleet-level tuning of motion and safety parameters |
| LLM2Swarm* | `llm2swarm` | Independent local action selection |
| **CORDON** | `cordon` | Calibrated semantic buffers and concurrent protective directives |

The asterisks follow the manuscript's convention for adapted methods. See [training and model selection](docs/learned.md) and [language baseline contracts](docs/llm_baselines.md) for the operational definitions.

### Main comparison and ablations

The [main design](configs/studies/main.toml) pairs eight methods across six scenarios. The [ablation design](configs/studies/ablation.toml) compares the full method with 17 variants on S6. The [ablation guide](docs/ablations.md) maps each row to its exact switch, including the separate effects of floor dominance and final filtering.

```bash
python reproduce.py --profile case --stages main ablation
python -m cordon episode --scenario S6 --variant no_reanchor --seed 7 --out runs/no_reanchor
python -m cordon verify runs/no_reanchor
```

Repeat the same command to resume an interrupted study. The runner checks the configuration, model and policy digests, and numerical source files before reusing trials. Choose a fresh `--out` directory after changing those inputs.

### Full evaluation budget

| Profile | Default episodes | Language backend | Intended use |
|---|---:|---|---|
| `smoke` | 149 | Surrogate | Test the pipeline, fault paths, and rendering |
| `case` | 66 | Surrogate | Follow two vehicles through complete missions |
| `pilot` | 298 | Surrogate | Check scenario-specific fleet sizes and paired aggregation |
| `paper` | 31,600 | Transformers | Run the full design with three Qwen model pairs |

The full plan allocates **9,600** episodes to the main study and **3,600** to ablations. It also includes fault injection, event response, scaling to 24 UAVs, a 4 × 4 risk sweep, and backbone comparisons. Training budgets of 2 million GCBF+ and 10 million MACPO environment steps, model selection, and calibration are additional costs.

```bash
python reproduce.py --profile paper --dry-run
python -m pip install -e ".[all,quantization]"
python reproduce.py --profile paper --download
```

The final command downloads large checkpoints and starts long-running experiments. Use `--stages main ablation` to narrow the run. The [reproduction protocol](docs/protocol.md) covers resource planning, checkpoint recovery, and the optional Llama configurations.

## Qwen inference

The CPU demo uses Qwen2.5-0.5B-Instruct for all four roles. It checks the tokenizer and weight shards, generates responses, runs 40 control ticks in S3, and replays the saved accelerations. Downloads require `--download` or a separate explicit download command. Inference reads local weights and fails if they are unavailable.

```bash
python reproduce.py --qwen-demo --download
python -m cordon.language.models check --config configs/qwen_cpu.toml
python scripts/check_language_paths.py --config configs/qwen_cpu.toml --out runs/paths05
```

| Role | [Full configuration](configs/qwen.toml) | Output |
|---|---|---|
| Deliberative | Qwen2.5-32B-Instruct | Fleet buffers, motion limits, precedence, and route hints |
| Remote reflex | Qwen2.5-7B-Instruct | Event-specific action and buffer |
| Onboard reflex | Qwen2.5-1.5B-Instruct, 4-bit | Local fallback under limited connectivity |
| Local baseline | Qwen2.5-3B-Instruct, 4-bit | Per-vehicle decisions for LLM2Swarm* |

![Two onboard Qwen checkpoints choose the same action but assign different probability mass to the largest buffer magnitude](docs/assets/qwen_probe.png)

*Measured CPU probes.* On the same intruder input, both checkpoints chose `CLIMB` and a modal multiplier of 3.0. The mass at 3.0 was **90.3%** for [0.5B](examples/inference/qwen05.json) and **49.2%** for [1.5B](examples/inference/qwen15.json). These are conditional token probabilities. They do not estimate collision risk. The [inference guide](docs/qwen.md) covers revisions, precision, constrained scoring, and rejected outputs.

## Results

### What the manuscript reports

![Success and collision rates for eight methods across six scenarios, redrawn from Table 4 of the manuscript](examples/reported/figures/fig01.png)

*Figure 1, redrawn from [Table 4](examples/reported/tables/table04.md).* The manuscript reports 90.5 ± 1.1% success and 0.5 ± 1.1% collisions for CORDON on S6. Error bars denote the reported standard deviations. The redraw command reads transcribed aggregates. It cannot recover the original paired trials.

### What ran locally

All 66 two-vehicle `case` trials reached their goals. With one seed per cell, success rates give no useful ranking. The S6 records show why the continuous metrics are worth inspecting.

| Local S6 run, seed 7 | Arrival time | Minimum clearance | Filter corrections |
|---|---:|---:|---:|
| Full CORDON | 24.10 s | 0.575 m | 40 |
| Without floor dominance | 24.05 s | 0.405 m | 66 |
| Without floor dominance or filtering | 26.55 s | 0.080 m | 0 |

The final row bypasses the filter, so its correction count is zero by construction. [Main trials](examples/case/main/episodes.csv) · [Ablation trials](examples/case/ablation/episodes.csv) · [Validation and limitations](docs/validation.md)

### Trace the evidence

| Evidence | Entry point | Scope |
|---|---|---|
| Manuscript redraws | [Figures](examples/reported/figures/) · [Tables](examples/reported/tables/) | Eleven PNG and vector PDF figures, fourteen CSV, Markdown, and LaTeX tables |
| Local simulations | [Short checks](examples/smoke/) · [Two-vehicle study](examples/case/) | Training logs, seeds, per-episode measurements, and summaries |
| Pretrained checkpoints | [0.5B paths](examples/inference/paths/summary.csv) · [1.5B paths](examples/inference/paths15/summary.csv) | Accepted and rejected replies, token counts, and replay checks |
| Earlier release | [Archived experiments](docs/results.md) | Eight-vehicle flight, solver diagnostics, and exhaustive calibration |

Open the bundled `index.html` and `replay.html` files locally after downloading the repository. Each report identifies its source. Simulation reports leave unobserved cells empty. Figures 10 and 11 always illustrate Appendix E.

## Verification and scope

```bash
python -m pytest -q
python scripts/verify_docs.py
python scripts/verify_bundle.py
python scripts/verify_artifacts.py
```

The [verification summary](examples/verification.json) covers the exported tables, 215 reduced-budget evaluation episodes, model probes, and a replay. The [documentation index](docs/README.md) links the implementation, mathematical details, and executable examples. See [Contributing](CONTRIBUTING.md) for checks to run before submitting a change.

For a single offline HTML edition with the technical guides and an interactive replay, run `python -m pip install -e ".[docs]"` followed by `python scripts/export_readme.py --out runs/README.html`. See the [export instructions](docs/protocol.md) for diagram support.

**Scope.** CPU verification covers pretrained 0.5B and 1.5B checkpoints. The full 32B/7B deployment, 3B local baseline, NF4 path, Llama comparisons, and full training budgets remain unverified. Service queues run on a virtual clock. Hardware inference latency is recorded separately. The simulator provides no certification for physical flight.

**Attribution.** The source manuscript is an anonymous ACL submission. This repository reconstructs its methods independently. When reporting a result, cite the manuscript for the method and identify the repository revision, profile, model revisions, seeds, and data source used for the experiment.
