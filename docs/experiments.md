# Running and auditing experiments

[Reproduction protocol](protocol.md) · [Scenario generator](world.md) · [Calibration](calibration.md) · [Learned controllers](learned.md) · [Language baselines](llm_baselines.md)

The `cordon` command exposes the individual steps of the experiment pipeline. Use it to isolate a controller, inspect an observation, reproduce a single flight, or run a paired study. The [paper runner](protocol.md) orchestrates training, calibration and plotting across studies.

Run these commands from the repository root after [installation](../README.md). All examples write to `runs/`, leaving the distributed records intact. The base configuration uses a deterministic surrogate for language outputs and the class factors from Table 8. For comparisons across machines, record the package versions, processor, solver, BLAS library and thread counts. Small numerical discrepancies can change subsequent decisions in closed-loop flight.

## Start with a single trajectory

```bash
python -m cordon audit --out runs/example.json
python -m cordon inspect --scenario S6 --seed 7 --out runs/scene.json
python -m cordon episode --scenario S6 --seed 7 --out runs/mixed
python -m cordon verify runs/mixed
python -m cordon report runs/mixed
```

The commands answer different questions about the same implementation.

1. `audit` reconstructs the Appendix E calculations using an illustrative magnitude distribution and object extent. Inspect the calibrated magnitude, matrix eigenvalue checks, deadline and endpoint choices.
2. `inspect` samples the initial mixed scene and records the serialized input, selected entities, raw magnitude distributions and geometric transformations.
3. `episode` runs the complete mission with the default control settings, saves every applied action and generates a report and replay check. Use `--no-report` or `--no-verify` to defer either operation.
4. `verify` creates an independent world with the recorded seed and re-integrates every saved command. It checks the tick sequence, entity positions at recorded frames, gate progress, terminal outcome, minimum clearance and path length. The default absolute tolerance for continuous quantities is $10^{-8}$.
5. `report` rebuilds the interactive replay, event summaries and flight plot from the saved record.

**A successful replay establishes consistency between recorded commands and the resulting motion.** It does not rerun the policy, mission logic, geometry compiler or numerical solver. To test decision reproducibility, repeat `episode` with identical inputs in a fresh directory and compare both `actions.jsonl` files and terminal summaries.

### Files produced by an episode

| File | Contents |
| --- | --- |
| `metadata.json` | Resolved settings, model backend, class factors, initial objects, goals and per-phase counts of agent steps |
| `summary.json` | Outcome, timing, clearance, planning, filtering and event-level counters for this flight |
| `actions.jsonl` | One joint set of applied three-dimensional accelerations per control tick |
| `frames.jsonl` | Sampled positions, vehicle velocities, ground-truth clearance, gates passed, guidance targets, limits, barrier residuals, corrections, solver status and slack |
| `events.jsonl` | Event triggers, deadlines, dispatch, preemption, resumption, analytical protection, injected faults, rejected outputs and model replies |
| `verification.json` | Replay status, control tick count, number of checked frames and maximum position error |
| `event_details.csv`, `event_summary.csv` | First effective protection, first controller read and first effective model response, with missing responses left blank |
| `flight.png`, `replay.html` | Plan view, clearance trace and an interactive timeline with event navigation |

Positions and clearances are measured in meters and simulation timestamps in seconds. Event `time` follows the virtual clock. When present, `read_at` is the first discrete controller tick that sees the result. If these timestamps differ, look for changes in motion after the controller read. Frames may be subsampled, but commands are stored at every tick.

### Reuse calibration and trained policies

The first command below applies factors fitted on the [enumerated calibration sample](../examples/results/enumerated/factors.json). The second uses a GCBF+ checkpoint produced by the `case` pipeline. For the latter, run `python reproduce.py --profile case --stages train` first.

```bash
python -m cordon episode --scenario S3 --seed 19 --factors examples/results/enumerated/factors.json --out runs/refit
python -m cordon episode --scenario S3 --seed 19 --variant gcbf_plus --checkpoint-dir runs/case/checkpoints --out runs/graph
python scripts/verify_artifacts.py
```

The checkpoint determines the learned policy weights. Other settings still come from the episode configuration. The second command therefore evaluates the checkpoint under the standalone episode defaults. Use `python reproduce.py --profile case --stages main` to reproduce the full `case` evaluation design. The verification script checks the distributed calibration, trajectory and study records.

## Configure the simulator

The [configuration loader](../cordon/config.py) applies section-level overrides to [default.toml](../cordon/resources/default.toml). The `[platform]` section supplies the control interval, vehicle radius, speed and acceleration limits, and vertical bounds to the components that use them. The geometry compiler inherits the prediction step and horizon from `[control]`. Unknown fields and duplicate definitions of inherited fields raise errors.

Save the following example as `runs/override.toml` after creating `runs/`.

```toml
[platform]
vmax = 1.8

[geometry]
confidence = 0.975

[geometry.class_caps]
intruder = 2.8
building = 2.0

[cognition]
slots = 2
jitter = false

[model]
epsilon = 0.05

[experiment]
seconds = 90.0
```

Changing $\epsilon$ changes the denominator of the calibration score. Refit the class factors using the same setting as the subsequent experiment. Relative model directories, factor paths and output folders resolve from the working directory.

```bash
python -m cordon calibrate --config runs/override.toml --out runs/recalibrated
python -m cordon episode --scenario S3 --seed 19 --config runs/override.toml --factors runs/recalibrated/factors.json --out runs/override-flight
```

### Methods and ablations

Pass the identifier to `episode --variant` or include it in a study's `variants` array. [Config.derive](../cordon/config.py) applies each change to the original base configuration. The [ablation guide](ablations.md) describes the experimental interpretation of individual switches.

| Identifier | Intervention |
| --- | --- |
| `cordon` | Run the full configured pipeline. |
| `mpc_cbf` | Use the shared mission reference, planner and barrier filter with fixed class-specific soft buffers. Disable language calls and analytical hedges. |
| `gcbf_plus`, `macpo` | Use a trained graph policy or constrained multi-agent policy to command acceleration. Both use the common physical filter by default. |
| `llm_waypoints` | Generate waypoint sequences that supply references to the local planner. |
| `semfilter_llm` | Generate isotropic safety margins for individual entities. |
| `uavgent`, `llm2swarm` | Use central parameter selection or independent per-vehicle decisions, respectively. |
| `floor` | Retain physical geometry, planning and filtering with language calls and hedges disabled. |
| `hedge_only` | Keep the analytical hedge and physical layer while disabling both model pathways. |
| `no_dominance` | Remove the planner-side guarantee that compiled geometry dominates the physical floor. |
| `no_filter` | Apply the unfiltered planner action while evaluating barrier diagnostics. |
| `no_floor` | Combine the planner-side dominance removal with bypass of the final physical filter. |
| `mode`, `quantile` | Choose the modal magnitude or the unadjusted quantile, respectively. |
| `no_grammar` | Generate unconstrained text with output validation and retry handling. |
| `no_salience` | Disable truncation to the globally salient entity set. |
| `no_ladder` | Keep the geometric bounds and skip the coarse connectivity check and soft-buffer reductions. |
| `no_hedge`, `no_reflex` | Disable analytical protection or event-driven model dispatch, respectively. |
| `no_deliberation`, `no_onboard` | Disable the deliberative endpoint or the onboard fallback, respectively. |
| `fixed_dispatch` | Select the remote reflex endpoint when connected and the onboard endpoint during link loss. |
| `lww` | For each recipient, retain the latest directive group under last-writer-wins semantics. |
| `no_reanchor`, `no_decay` | Freeze geometry at its snapshot or hold directive weights constant during their lifetime. |

The fixed MPC-CBF multipliers are 1.18 for buildings, 1.32 for ground vehicles, 1.45 for intruders, 1.36 for gust zones and 1.10 for other UAVs. These are reproduction choices, specified independently of the manuscript's success and collision rates. A shared scenario and seed give all methods the same initial layout and disturbance streams. Their subsequent states can diverge as their actions differ. The event detector remains active for instrumentation even when all protection and model pathways are disabled.

### Fault injection

The `--fault` option selects one of six conditions. The default `fault_rate` is 0.30. For output and latency faults it controls sampling of model jobs. For outages it specifies the fraction of the episode assigned to disconnection windows.

| Condition | Effect |
| --- | --- |
| `none` | Nominal operation |
| `shrink` | Reduce selected buffer predictions to the minimum isotropic magnitude |
| `inject` | Place misleading text in scene annotations |
| `corrupt` | Introduce incomplete or invalid output records to exercise identifier and schema checks |
| `latency` | Multiply the simulated service duration of affected jobs by five |
| `outage` | Generate a separate schedule of link interruptions for each vehicle |

The deterministic surrogate can check the annotation path for `inject`. Evaluating a model's response to the text itself requires [local language model weights](qwen.md).

## Run a paired study

A study file contains a single `[study]` section. The trial matrix is the Cartesian product of `scenarios`, `variants`, `faults`, `sizes`, `seeds` and the episode indices within each seed group. `sizes = [0]` selects the scenario's Table 3 fleet size. Use explicit positive sizes for a scaling experiment.

For one episode per group, the root seed is the episode seed. For multiple episodes, a deterministic 32-bit seed is drawn with `numpy.random.SeedSequence([root, index]).generate_state(1)[0]`, using a zero-based index. All variants reuse each derived seed. Duplicate seed values are rejected.

```bash
python -m cordon study configs/studies/pilot.toml --config configs/quick.toml --out runs/pilot-study --workers 3 --dry-run
python -m cordon study configs/studies/pilot.toml --config configs/quick.toml --out runs/pilot-study --workers 3
```

The first command prints the design and trial count. The second runs or resumes the 36-trial study. A standalone study uses the selected configuration and existing checkpoints directly. It does not train policies or recalibrate factors automatically. Keep its output separate from `runs/pilot/`, which the higher-level runner uses for a different matrix.

| Design in [configs/studies](../configs/studies/) | Planned trials | Purpose |
| --- | ---: | --- |
| `smoke.toml` | 24 | Six scenarios, two methods, two seeds and a 3 s limit for basic execution checks |
| `pilot.toml` | 36 | Six scenarios, three seeds and two methods with a 120 s limit |
| `runtime.toml` | 12 | Single-seed component comparisons in S6 |
| `disruptions.toml` | 6 | One S6 episode for each fault condition |
| `scale_check.toml` | 5 | Short 4 s trials with 4, 8, 12, 16 and 24 vehicles |
| `main.toml` | 9,600 | Six scenarios × eight methods × five groups × 40 episodes |
| `ablation.toml` | 3,600 | Eighteen S6 configurations × 200 episodes |
| `faults.toml` | 8,400 | Seven methods × six fault conditions × 200 episodes |
| `scale.toml` | 3,000 | Five fleet sizes × three methods × 200 episodes |
| `events.toml` | 2,000 | Five methods × nominal and outage conditions × 200 episodes |
| `backbones.toml` | 600 | Two methods and an unconstrained decoding diagnostic for one model configuration |

### Checkpoints and study outputs

The [study runner](../cordon/experiments/study.py) writes a `manifest.json` with the design, resolved configuration, factors, numerical source fingerprint and applicable model and policy checksums. The first scan of large weights and tokenizer files can take time. A real-model study requires `--workers 1` so a single process can reuse loaded models.

Each completed trial is written atomically under `trials/`. Reissuing the command restores compatible records and schedules missing trials. If inputs change, use a fresh output directory. Study summaries use the following files.

| File | Unit of analysis |
| --- | --- |
| `episodes.csv` | One row per trial, including the episode seed and its parent seed group |
| `summary.csv`, `summary.json` | One row per scenario, fleet size, fault, backend and method. The JSON file contains an array of these rows. |
| `comparisons.csv` | Paired differences for eligible metrics. No comparisons are produced when resampling is disabled or there are fewer than two complete pairs. |
| `event_details.csv` | One row per event for designs with `events = true` |

## Read the metrics

The first name in each row is the episode key. The second, when present, is its summary field. The [episode loop](../cordon/experiments/episode.py) computes the raw quantities and the [statistics module](../cordon/experiments/statistics.py) defines the aggregation.

| Field | Definition and denominator |
| --- | --- |
| `success` / `sr_pct` | Every UAV crosses all required gates in order, reaches its goal ball, and avoids collision. The denominator includes all episodes. |
| `collision` / `cr_pct` | Any true contact with a solid obstacle, gate or other UAV. Timeouts are recorded separately. |
| `dmin` / `dmin_m` | Minimum ground-truth clearance over all agents and swept control intervals. Contact sets the minimum to zero. |
| `goal_time` / `goal_s` | Completion time in seconds, conditional on success. The default goal radius is 0.45 m. |
| `pi` / `pi_pct` | $100(L/L_0-1)$ on successful episodes. $L$ is total fleet path length and $L_0$ sums straight-line distances to goal centers. Stopping at the goal-ball boundary can produce a slightly negative value. |
| `dmr` / `dmr_pct` | Fraction of resolved event requests that miss their deadline, are lost or are rejected. Pending requests before their deadline are excluded. The episode field is null when no request resolves. |
| `fv` | Sum of contiguous intervals per UAV during which the minimum barrier value within filter range is below $-10^{-7}$. A continued violation counts once. |
| `floor_violation_ticks` | Number of agent ticks in those intervals. This tracks estimated floor penetration separately from physical contact. |
| `no_go` | Agent ticks spent using a hold reference after a failed connectivity check. |
| `ladder_steps` | Total discrete buffer reductions on check frames, counting repeated reductions after recompilation. |
| `plan_failures` | Failed planning attempts that fall back to braking. |
| `cap_recoveries` | Feasible plans requiring a transition back to a speed or altitude constraint. |
| `infeasible_filters` | Filter projections that fail to produce a feasible command within tolerance. With filtering disabled, inspect `barrier_residual_failures`. |
| `mean_protection_ms` / `protection_ms` | Mean simulated delay to the first matching protection over covered events. `unprotected` counts events without one. |
| `mean_model_ms` / `model_ms` | Mean simulated delay to the first matching model protection, conditional on receiving one. |
| `mean_inference_ms` / `inference_ms` | Measured inference duration over calls with timing information. The simulated scheduler maintains a separate clock. |

### Group estimates and paired uncertainty

Within each design cell, the implementation computes a mean over defined episodes for each seed group, then reports the equally weighted mean and sample standard deviation of the group means. The `_groups` suffix gives the number of contributing groups. Fewer than two groups leave the standard deviation undefined. For `invalid_pct`, the within-group estimate pools invalid outputs and generation attempts, including retries.

For each scenario, fleet size, fault and backend, the comparison code checks that methods share identical `(seed_group, seed)` keys. When CORDON is present it is method A in each comparison. Otherwise the runner enumerates all pairs. Each estimate is **A minus B** in the units of the reported metric. The bootstrap resamples episode differences directly. Its weighting can differ from the equal-group summaries when groups have unequal counts of defined outcomes.

The 2.5th and 97.5th percentiles of resampled means form the 95% interval. The two-sided test subtracts the observed difference from each bootstrap replicate and uses a plus-one correction for the tail count and resample count. Constant differences have no reported $p$-value. No adjustment is made for multiple comparisons. Time and path comparisons require both methods to succeed on the same episode, so always report the complete-pair count and the success rates. Small diagnostic matrices use `bootstrap = 0` and support descriptive checks only.

## Use the Python API

```python
from pathlib import Path

from cordon.config import load_config
from cordon.experiments.episode import simulate
from cordon.experiments.replay import verify
from cordon.reporting.playback import export_reports

config = load_config().derive(variant="cordon", fault="outage", seconds=120)
episode = simulate(config, scenario="S6", seed=19)
folder = Path("runs/custom")
episode.save(folder)
export_reports(episode, folder)
print(episode.summary["outcome"], verify(episode))
```

Set `capture=False` when only aggregate statistics are needed. Replay verification requires the captured action and frame records. A custom CORDON model can implement the [Backend protocol](../cordon/language/request.py) and be passed as `simulate(..., backend=my_backend)`. It returns a `Reply` with a normalized distribution over 21 magnitude bins for each `Proposal`. The four language baselines require `complete_json` as described in the [interface guide](llm_baselines.md). Record the revision and precision of an external backend separately because the episode metadata uses the configured backend name. For custom three-dimensional scenes, see [World.from_scene](../cordon/simulation/world.py) and [SceneOracle](../cordon/calibration/scene.py).
