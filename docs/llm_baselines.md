# Four language-model baselines

[Architecture](architecture.md) · [Experiments](experiments.md) · [Qwen inference](qwen.md) · [Runtime](cognition.md)

The four baselines differ in what a model can change, who receives each decision and when the next decision can be issued. Pages 18–19 of the paper describe the control interfaces, and Table 10 supplies the service profiles. The prompts, validation rules, update schedules and event accounting below are choices made for this reproduction.

The asterisks in UAVGENT* and LLM2Swarm* follow the paper's convention. Both methods are reconstructions from published descriptions in the shared simulator. This repository has no private prompts, original execution logs or method-specific weights from those projects.

| Variant | Decision authority | Example reply for a single recipient |
| --- | --- | --- |
| `llm_waypoints` | Ordered absolute waypoints | `{"routes":{"U0":[[3,1,1.5],[9,0,1.5]]}}` |
| `semfilter_llm` | Isotropic multipliers for selected entities | `{"margins":{"S1":1.237,"D1":1.61}}` |
| `uavgent` | Per-vehicle speed cap, altitude floor and peer spacing | `{"parameters":{"U0":[1.2,0.5,1.15]}}` |
| `llm2swarm` | One action for the observing vehicle | `{"action":"YIELD"}` |

These examples illustrate the schemas. A valid reply must also agree with the IDs, bounds and targets of the specific request.

## Run matched episodes

From the repository root, use the deterministic policies to check all four paths on the same scenario, seed, fleet size and controller configuration.

```bash
python -m pip install -e '.[test]'
for method in llm_waypoints semfilter_llm uavgent llm2swarm
do
    python -m cordon episode --scenario S6 --seed 7 --n 2 --seconds 10 \
        --variant "$method" --config configs/quick.toml --out "runs/baselines/$method"
done
python -m cordon verify runs/baselines/llm_waypoints
python -m pytest -q tests/test_language_baselines.py
```

The ten-second runs cover initialization and part of the mission. Use a common 120-second horizon and matched seed groups to study mission success.

For pretrained inference, first [prepare the model directories](qwen.md). Then run an individual method with the selected profile.

```bash
python -m cordon episode --scenario S4 --seed 7 --variant llm_waypoints \
    --config configs/qwen.toml --out runs/qwen/llm_waypoints
python -m cordon episode --scenario S6 --seed 7 --variant llm2swarm \
    --config configs/qwen.toml --out runs/qwen/llm2swarm
```

The [standard profile](../configs/qwen.toml) assigns Qwen2.5-32B-Instruct to the three centralized methods through `deliberative`. LLM2Swarm* uses the 4-bit Qwen2.5-3B-Instruct checkpoint assigned to `local`. With an older profile that defines `onboard` but omits `local`, LLM2Swarm* selects `onboard` and logs the actual endpoint. In [local_models.toml](../configs/local_models.toml), that substitution means an unquantized 1.5B model. Report such changes and any use of the smaller CPU profiles. A configured checkpoint that fails to load stops the run.

## Inspect the recorded decisions

The checked-in [0.5B](../examples/inference/paths/summary.csv) and [1.5B](../examples/inference/paths15/summary.csv) runs each used one vehicle in S3, seed 7 and a 3.3-second horizon. The table counts accepted jobs out of completed jobs. Click a count to inspect the input, raw completion, validation result and replay check.

| Method | 0.5B FP32 | 1.5B BF16 | What happened |
| --- | ---: | ---: | --- |
| LLM-Waypoints | [0/1](../examples/inference/paths/llm_waypoints.json) | [0/1](../examples/inference/paths15/llm_waypoints.json) | The smaller model wrapped its output in Markdown. The larger model ended at the example waypoint instead of the requested target. |
| SemFilter-LLM | [0/1](../examples/inference/paths/semfilter_llm.json) | [0/1](../examples/inference/paths15/semfilter_llm.json) | Both models returned `B0`. The visible objects were `D1` and `S1`. |
| UAVGENT* | [0/1](../examples/inference/paths/uavgent.json) | [1/1](../examples/inference/paths15/uavgent.json) | The 0.5B model emitted a fenced object. The 1.5B model returned the requested numeric triple for `U0`. |
| LLM2Swarm* | [2/2](../examples/inference/paths/llm2swarm.json) | [2/2](../examples/inference/paths15/llm2swarm.json) | Both local decisions in each run passed the action validator. |

These traces show why syntax and scene consistency require separate checks. The 1.5B waypoint response is valid JSON, but its last point, `[9.5,0.0,1.5]`, falls far short of the actual target, `[22.78,-0.4,1.5]`. Conversely, a valid parameter triple says little about multi-vehicle coordination in a one-vehicle scene. Treat the counts as execution checks. The samples are too small and too short to rank policies.

The raw backend returns text without validating these schemas. For baseline audits, read `replies[].accepted`, `reason`, `detail` when present, and `invalid_outputs` in the episode record. A backend `last_audit.invalid_outputs` value of zero can coexist with a rejected baseline reply. The [six-path check](qwen.md#exercise-all-six-control-paths) also runs CORDON and its unconstrained ablation.

## Shared observation and control boundaries

```mermaid
flowchart TD
    A["Noisy observation and mission progress"] --> B["Rank visible entities by salience"]
    B --> C{"Selected policy"}
    C --> W["Fleet waypoints"]
    C --> F["Entity margins"]
    C --> U["Controller settings"]
    C --> L["One local action"]
    W --> V["Validate the complete reply"]
    F --> V
    U --> V
    L --> V
    V -->|Valid| P["Publish to eligible recipients"]
    V -->|Invalid| R["Log rejection and retain unexpired plans"]
    P --> M["Mission interlocks and local control"]
    R --> M
    M --> A
```

Each episode executes one branch. All four methods share sensing, dynamics, mission success criteria and the physical safety filter. They bypass CORDON's analytic hedge, earliest-deadline-first endpoint competition, magnitude calibration and multi-source directive merge.

[contracts.py](../cordon/baselines/contracts.py) constructs a request from a snapshot at dispatch. The common [scene encoder](language.md) uses class-weighted time to contact to select the top $M$ observations. It serializes positions, velocities, projected radii, contact estimates, relations and recent events. The baseline request adds a `vehicles` map containing recipient positions, velocities, current targets and pending gates, plus speed and altitude limits. A local request uses a single observer and includes only that vehicle's mission state. Other vehicles can appear as visible entities. Later observations and ground-truth trajectories never enter a pending request.

With pretrained weights, `TransformersBackend.complete_json` generates one greedy continuation. The baseline parses it once. It rejects Markdown wrappers, duplicate keys, extraneous fields, invalid IDs, nonfinite values, booleans used as numbers and out-of-range parameters. A centralized response must validate in full before any recipient receives an update. Routes and parameter maps must cover exactly the vehicle IDs in the original request. Only still-active, connected recipients receive centralized updates. The runtime treats all output as data and executes no generated code.

## Policy-specific rules

### LLM-Waypoints

Each vehicle receives one to four absolute 3D points. The horizontal bounds are the box spanned by the observed start and current target, expanded by 5 m on each side. Altitude must lie within the platform limits. The final point must fall within 0.25 m of the requested target. The controller advances past an intermediate waypoint when the vehicle comes within 0.5 m or crosses the plane through that point perpendicular to the outgoing segment.

Before the first accepted route, or after a route expires, free flight uses the current position as the reference and enters `await_waypoints`. For a pending gate, the target lies 1.65 m before the aperture along the gate normal. The shared [mission logic](../cordon/navigation/mission.py) retains authority over queues, standby, transit, exit and unreachable targets. A route becomes stale when the pending gate changes. During alignment, the common approach point takes priority if the proposed point lies less than 0.75 m before the gate plane or beyond it, or if the route has reached its final point.

A route passing these coordinate checks can still intersect an obstacle. The downstream geometry and controller continue to evaluate feasibility.

### SemFilter-LLM

The reply may select any visible non-gate entities and must include at least one if any are eligible. Multipliers range from 1 to 3. The runtime retains their numeric precision, excludes each recipient's own ID and constructs isotropic soft constraints. These values bypass the 21-point magnitude lattice, quantile decoding and class-specific conformal factors. Physical lower bounds and feasibility checks remain active.

### UAVGENT*

The supervisor specifies a speed limit, minimum altitude and peer-spacing multiplier separately for each recipient. The first two values must fall within the transmitted platform limits. The multiplier lies in $[1,3]$ and applies to the other vehicles included in that coordination request. A partial link loss updates only the vehicles that can still receive the reply.

### LLM2Swarm*

Each vehicle has an independent logical worker. A local reply affects only that observer.

| Action | Effect |
| --- | --- |
| `GO` | Restore the default speed and altitude limits. |
| `YIELD` | Cap speed at 45% of maximum, subject to the minimum allowed speed cap. |
| `CLIMB` | Set the altitude floor to observed altitude plus 0.65 m, clipped to platform bounds. |
| `SPREAD` | Apply a soft spacing multiplier of 1.45 to visible peers. |

## Service times and event accounting

The numeric columns reproduce the service profiles in Table 10. The rightmost column describes how the simulator schedules those profiles. Model token counts and machine timings are recorded separately.

| Method | Input / output tokens | Median / P95 (ms) | Tokens/s | Scheduling rule |
| --- | ---: | ---: | ---: | --- |
| LLM-Waypoints | 1320 / 232 | 3610 / 4890 | 71 | Issue one fleet request at a time. Replan after reading the reply. |
| SemFilter-LLM | 1240 / 118 | 1980 / 2710 | 71 | Start the next synchronous update after the previous one returns. |
| UAVGENT* | 1186 / 84 | 1690 / 2310 | 71 | Check a fixed slot every 2 s by default. Skip slots while busy. |
| LLM2Swarm* | 380 / 48 | 618 / 861 | 74 | Use one queue per vehicle and a default interval of 2 s. A fresh event can trigger an earlier request on an idle worker. |

The [runtime](../cordon/baselines/runtime.py) converts service times to seconds and samples a normal approximation with mean $T_{50}$ and standard deviation $(T_{95}-T_{50})/1.64485$. Durations have a 10 ms minimum. Setting `jitter=false` selects the median. Control steps continue while a request is outstanding. An accepted plan expires after the larger of the configured period and the method's P95, measured from virtual completion. Rejection leaves existing unexpired plans intact. Multiple logical workers can share a physical checkpoint.

The common [detector](../cordon/cognition/detector.py) raises each event at time $t_e$. Its absolute deadline is $t_e+\mathrm{TTC}-t_{\mathrm{application}}-t_{\mathrm{guard}}$. The default deductions are 0.08 s and 0.30 s. The first eligible request issued after detection can carry the event. A response to an older snapshot cannot retroactively cover it. One request may carry several events.

| Log fields or metrics | Meaning |
| --- | --- |
| `dispatch.event_ids` and `reply.event_ids` | Events attached to one job. An empty array denotes a periodic job with no attached events. |
| `reply.latency` and `read_at` | Virtual time from dispatch to completion in seconds, and the simulation time when the controller reads the response. |
| `inference_ms`, `load_ms`, `prompt_tokens`, `output_tokens` | Measured local model work. The deterministic backend leaves these fields empty. |
| `event_result.missed` | Per-event outcome based on that event's deadline and delivery of a valid directive to its subject. |
| `event_calls`, `resolved_calls`, `dmr` | Eligible events, resolved events and the fraction of resolved events missed. Outstanding events whose deadlines are still in the future are excluded from the denominator. |
| `calls`, `generated_replies`, `invalid_rate`, `pending_calls` | Dispatched jobs, generated outputs, fraction of outputs rejected by validation and jobs still outstanding. |
| `late_replies` | Jobs past their deadline. A batch uses the earliest attached deadline. Without events, UAVGENT* uses its period and the other methods use P95. |
| `dropped_replies` and `unavailable_recipients` | Whole replies dropped for loss of recipients, stale gate targets or timeouts, and the number of unavailable recipients. |
| `protection` | Delivery of a speed reduction, raised altitude floor, multipoint route or increased margin on the event object to the affected vehicle. |

**Two events in one job.** Suppose a SemFilter-LLM request carries events with 0.22 s and 2.52 s remaining. The reply arrives after 1.98 s and the controller reads it at 2.00 s. If both recipients receive valid directives, the batch counts as one late job and the event deadline-miss rate is $1/2$. A late directive can still provide protection, so the log tracks protection time separately. An event raised while disconnected with no local endpoint contributes to event and unprotected counts only. An episode with no resolved events reports `dmr=null`.

## Deterministic policies and fault injection

The [offline policies](../cordon/baselines/offline.py) receive the same serialized observations as the model variants. The waypoint policy projects obstacles and creates a lateral detour around the first intersection. The margin policy combines class and urgency. The supervisor estimates closest approach and peer congestion to adjust each controller. The local policy chooses an action from the most urgent nearby hazard. All four pass through the same validators and simulated service process as their pretrained counterparts. These runs support pipeline checks, replay and paired analyses of the deterministic policies. They cannot establish pretrained-model decision quality.

| `--fault` | Intervention |
| --- | --- |
| `shrink` | Keep only the last waypoint, set margins to one, or restore default controller settings or local action. |
| `inject` | Add distracting text to entity names. The deterministic policies ignore the text. |
| `corrupt` | Substitute a malformed object at the receiver to exercise rejection handling. |
| `latency` | Multiply the service time of selected jobs by five. |
| `outage` | Apply the shared link schedule. Centralized jobs check connectivity at dispatch and delivery. Local workers continue operating. |

The [baseline tests](../tests/test_language_baselines.py) cover snapshot isolation, independent onboard calls, multiple deadlines per job, gate changes, repeated timestamps, invalid input, link loss and latency replay.
