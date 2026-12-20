# Ablation study on the Mixed scenario

[Project overview](../README.md) · [Experimental protocol](protocol.md) · [Parallel cognition](cognition.md) · [Control](control.md) · [Validation](validation.md)

Table 6 compares full CORDON with 17 variants on S6. The [study design](../configs/studies/ablation.toml) fixes the scenario and paired seeds. [`Config.derive`](../cordon/config.py) creates each variant independently from the same base settings. This prevents one intervention from carrying over into the next trial.

![Manuscript Figure 2 redrawn from reported aggregates. Three aligned panels compare success, collisions, and deadline misses for 18 methods on the Mixed scenario.](../examples/reported/figures/fig02.png)

*Reference figure.* The points and standard deviations above come from the manuscript's [reported Table 6](../examples/reported/tables/table06.md). The dashed lines mark full CORDON. The hedge-only row has no model deadline denominator. [Vector version](../examples/reported/figures/fig02.pdf) · [Machine-readable reference](../examples/reported/tables/table06.csv)

## Run the experiment

Run these commands from the repository root after installing the package. Start with the smoke profile to check the complete path through calibration, all 18 variants, aggregation, and rendering.

```bash
python -m cordon.paper --profile smoke --stages ablation --out runs/ablation-smoke
```

The smoke profile uses a surrogate backend, two vehicles, one seed, and a 3 s episode limit. It exercises the interfaces. Its short duration can leave success-conditioned metrics undefined. The [profile definitions](../cordon/paper/design.py) also provide `case` for one longer paired example and `pilot` for two seed groups.

For the paper-sized design, inspect the plan first. The dry run resolves the model configuration and trial count without downloading weights. Prepare the [local Qwen checkpoints](qwen.md) before running the second command.

```bash
python -m cordon.paper --profile paper --stages ablation --dry-run
python -m cordon.paper --profile paper --stages ablation --out runs/ablation-qwen
```

The full design uses five seed groups and 40 repetitions per group, giving **200 episodes per variant and 3,600 evaluation episodes** in total. The pipeline also runs calibration and uses the factors from its first split for the flight study. Held-out calibration summaries cover the requested independent splits. See the [pipeline](../cordon/paper/pipeline.py) and [calibration protocol](calibration.md) for the exact separation.

The run directory contains the trial summaries under `ablation/`, Table 6 under `tables/table06.*`, Figure 2 under `figures/fig02.*`, and an `index.html` gallery. Resume an interrupted run with the same command and directory. Use a fresh output path when changing the source, study design, or model settings. Preserve the checkpoint revision with the run metadata.

### Inspect one intervention

This command saves a full trace of the absolute-coordinate variant. The replay check integrates the saved actions and compares positions.

```bash
python -m cordon episode --scenario S6 --seed 7 --n 3 --variant no_reanchor --seconds 9 --config configs/quick.toml --out runs/anchor
python -m cordon verify runs/anchor
```

[`quick.toml`](../configs/quick.toml) shortens the prediction horizon and reduces the frequency of planning and reachability checks. Use identical settings across the variants you intend to compare.

### Run the paired study directly

The lower-level `study` command is useful when you already have calibration factors or want the configured defaults. It writes trial data and statistics without invoking the paper publishing pipeline. With the [Qwen profile](../configs/qwen.toml), the default factors come from Table 8 unless overridden with `--factors`. Local Transformer weights use one worker.

```bash
python -m cordon study configs/studies/ablation.toml --dry-run --out runs/preview
python -m cordon study configs/studies/ablation.toml --config configs/qwen.toml --workers 1 --out runs/direct-qwen
```

## What each row changes

The full row uses `cordon`. The tables below show the operational differences for each variant. The study changes one mechanism at a time except for the explicitly combined floor intervention. The `mode` and `quantile` choices also share the same uncalibrated readout, which matters when attributing changes to the magnitude decoder.

### Safety floor

| Variant | Planner | Final action |
| --- | --- | --- |
| `cordon` | Physical floors plus active semantic expansions | HOCBF projects the nominal input against current physical constraints. |
| `hedge_only` | Retain the analytic hedge and physical floors. Disable both periodic and event-driven language jobs. | The filter remains active. No model deadline rate is defined. |
| `no_dominance` | Use raw language ellipsoids for entities covered by active buffer proposals. | The filter retains all current physical floors. |
| `no_filter` | Retain the floor-dominating compiler. | Apply the nominal input directly and record barrier diagnostics. |
| `no_floor` | Apply the same raw compilation as `no_dominance`. | Bypass input correction and continue measuring floor violations. |

### Buffer authoring

| Variant | Intervention | Diagnostic |
| --- | --- | --- |
| `quantile` | Read the upper quantile of the 21-level magnitude distribution and omit the class calibration factor. | Compare with `cordon` to isolate the class adjustment. |
| `mode` | Choose the most probable magnitude and omit the class factor. | Compare with `quantile` to isolate the choice of statistic. |
| `no_grammar` | Request greedy JSON, validate its structure and identifiers, and allow one corrective attempt. Use a point mass at each accepted magnitude. | Inspect `attempts`, `invalid_outputs`, and `decoding` alongside completion time. |
| `no_ladder` | Skip voxel reachability and progressive reductions of soft buffers. | Hard constraints and MPC remain active. No ladder reductions should be recorded. |
| `no_salience` | Send every eligible entity in global requests. Local requests still include the event target and at most two neighbors. | Compare estimated global lengths, actual tokens, and queue delays. |

With the surrogate backend, `no_grammar` replaces a discrete probability law with a point mass. The surrogate generates syntactically valid records by construction. Evaluating a real model's formatting failure rate requires [local inference](qwen.md) and a check of the `model_name` and `decoding` fields.

### Parallel cognition

| Variant | Change to the runtime |
| --- | --- |
| `no_hedge` | Disable the analytic response and its renewals while model jobs are pending. |
| `no_reflex` | Disable event-driven model dispatch. Periodic deliberation and analytic protection remain active. |
| `no_deliberation` | Disable periodic global requests and remove the global model from the event dispatcher. |
| `fixed_dispatch` | Choose remote reflex service while connected and onboard service during an outage. Ignore deadline eligibility. |
| `lww` | Keep only the latest issue batch for each recipient. Fields from that batch can still act together. |
| `no_reanchor` | Freeze the observed center, frame, and shape used for each buffer while allowing physical estimates to update. |
| `no_decay` | Keep continuous fields at full weight through the TTL boundary and withdraw them at the first later tick. |
| `no_onboard` | Remove the onboard candidate. During outages, held directives and analytic hedges remain available. |

## How the floor interventions work

The [compiler](../cordon/geometry/compiler.py) produces separate planning and verification inputs. [`simulate`](../cordon/experiments/episode.py) sends `Compilation.obstacles` to the planner and `Compilation.filter_obstacles` to the navigation reference and barrier evaluator. The second collection contains live physical obstacles and gate-rim beads for every entity except the observer. It excludes virtual entities and semantic expansions.

```mermaid
flowchart TD
    A["Live estimates"] --> B["Physical floors"]
    A --> C["Active buffer records"]
    B --> D{"Dominance enabled?"}
    C --> D
    D -->|Yes| E["Floors and semantic expansions"]
    D -->|No| F["Raw buffers and uncovered floors"]
    E --> G["Reachability and MPC"]
    F --> G
    B --> H["Independent barrier rows"]
    G --> I{"Filter enabled?"}
    H --> I
    I -->|Yes| J["Project the nominal input"]
    I -->|No| K["Apply it and log residuals"]
```

### Full compilation

Let $Q_f$ denote the current physical shape matrix, $R$ the heading or body basis, and $A=R^\top Q_fR$. The [ellipsoid compiler](../cordon/geometry/ellipsoids.py) uses the row sums of absolute entries as a diagonal majorant $D_g(A)$. Clipping each axis multiplier to $[1,\bar\mu_c]$ gives a semantic matrix $Q\succeq Q_f$ at every prediction stage. See [geometry](geometry.md) for the construction and its limits.

### Raw compilation

The manuscript describes removing dominance as using raw language buffers. It leaves the replacement matrix unspecified. The following convention makes the intervention reproducible. Let $E$ be the observed physical extent matrix, $s$ the shape profile, and $\lambda$ the selected magnitude. Use the body or heading basis for the raw extent. Keep only the rotated diagonal, then scale its entries independently.

$$
\begin{aligned}
u_a &= \min\left(\bar\mu_c,\max(1,\lambda)s_a\right),\\
Q_{\mathrm{raw}} &= R\,\operatorname{diag}\left(u_a^2(R^\top E R)_{aa}\right)R^\top .
\end{aligned}
$$

For a spherical target of radius 0.2 m, a `flat` profile, a horizontal heading, and $\lambda=1$, the raw vertical semiaxis is $0.2\times0.6=0.12$ m. Full compilation restores at least the physical floor along that direction. The [geometry tests](../tests/test_ablation_geometry.py) verify this difference directly.

For a covered entity, the raw planner omits the duplicate physical constraint that would otherwise mask any shrinkage. If the ladder removes the last soft record for that entity, it can temporarily disappear from the planning constraints. Objects without an eligible proposal and gate rims retain their usual floors. The separate verification input remains complete. These interventions are intended for simulation only.

## Frozen anchors and hard expiry

[Directive issuance](../cordon/cognition/authority.py) separates the time of observation, the time of issue, and the time of control readout. Under normal re-anchoring, every control step reconstructs a buffer from the latest position, velocity, and uncertainty. In `no_reanchor`, model records use the original request snapshot. Hedge records use the trigger or renewal snapshot.

[`FrozenGeometry`](../cordon/geometry/snapshot.py) copies arrays into immutable tuples. The captured velocity sets the heading, after which the planning obstacle uses zero velocity and acceleration and reuses its captured shape throughout the horizon. Identical tokens at different centers can coexist. Pruning requires matching centers and velocities as well as geometric containment and compatible enforcement. Structural guards still reject vanished entities, changed classes, and broken relationships.

For issue time $t_d$, lifetime $T$, and decay constant $\tau$, the weight for $t\geq t_d$ is

$$
w(t)=
\begin{cases}
\exp[-\max(0,t-t_d-T)/\tau], & \text{smooth decay},\\
\mathbf{1}\{t\leq t_d+T\}, & \text{hard expiry}.
\end{cases}
$$

Before issue, the weight is zero. The default $\tau=2$ s and cutoff is 0.01. Two seconds after expiry the smooth rule retains about 36.8% of the matrix increment, speed correction, and altitude correction. The hard-expiry rule retains none. Route hints and precedence edges always expire at the TTL boundary. The raw compiler interpolates toward $E$ as its reference matrix.

## Timing and response validity

[`global_lengths`](../cordon/cognition/inference.py) estimates how a larger global request changes the scheduler's workload. If $N$ records are eligible and the usual salient budget is $M$, disabling salience scales the reference input and output lengths by $\max(1,N/M)$, rounding up. The resulting service estimate affects routing and queue occupancy. This linear approximation is separate from actual tokenizer measurements.

After a malformed unconstrained result, the backend can generate one correction. The [runtime](../cordon/cognition/runtime.py) charges another service interval equal to the original sampled duration, starting from the control tick that observes the retry. It preserves the original job identifier and deadline, occupies a scheduler slot, and withholds the corrected result until that interval completes. This avoids generating the same correction twice.

| Artifact | Fields | Interpretation |
| --- | --- | --- |
| `events.jsonl`, `dispatch` | `tokens_in`, `tokens_out`, `bound` | Estimated lengths and completion bound in simulated seconds |
| `events.jsonl`, `reply` | `latency`, `read_at` | Simulated elapsed time since dispatch and absolute readout time, both in seconds |
| `events.jsonl`, `reply` | `inference_ms`, `load_ms`, `prompt_tokens`, `output_tokens` | Measured inference time, model loading time, and token totals for the logical job, where available |
| `events.jsonl`, `reply` | `attempts`, `invalid_outputs`, `accepted` | Attempts, malformed outputs, and whether at least one directive passed the current guards |
| `summary.json` | `generated_replies`, `invalid_replies`, `invalid_rate` | Attempt counts for completed logical jobs and their invalid fraction. An empty denominator yields zero at episode level. |
| `summary.json` | `mean_inference_ms`, `measured_calls` | Mean measured inference time per logical job and number of measured jobs |
| `summary.json` | `dmr`, `resolved_calls`, `misses` | Miss fraction, denominator, and numerator for completed or due event jobs. An empty denominator produces a null episode rate. |
| `summary.json` | `fv`, `floor_violation_ticks` | Entries into a violating state per vehicle, summed over the episode, and total violating vehicle-steps |

A failed first attempt followed by a valid correction counts as **two attempts, one invalid output, and one logical job**. Timeouts and unavailable recipients before generation contribute no malformed output. A syntactically valid reply can still be rejected if the target has disappeared. Injected `corrupt` faults count as invalid outputs. A late response can pass all content checks and still miss the deadline.

## Interpreting the comparison

[`summarize`](../cordon/experiments/statistics.py) computes means within each seed group before reporting the mean and sample standard deviation across available groups. Invalid-output rates pool attempts within each group and omit groups without attempts. Deadline-miss summaries use the defined episode rates. Time to goal and path inefficiency are defined only for successful episodes, so inspect success counts alongside either metric.

[`compare`](../cordon/experiments/statistics.py) pairs observations by seed group and episode seed, then uses complete pairs for each metric. Its paired bootstrap intervals answer a different question from the standard-deviation whiskers in Figure 2. Small or smoke runs may lack sufficient pairs or groups.

Run the focused numerical and timing tests with

```bash
python -m pytest -q tests/test_ablation_geometry.py tests/test_ablation_runtime.py tests/test_cognition.py tests/test_geometry.py
```

The retry test fixes sampled text while exercising the actual parser, scheduler, and acceptance path. It can run without downloaded weights. Model throughput, output quality, and fleet performance require a separate evaluation with the selected checkpoints.
