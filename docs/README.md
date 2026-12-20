# CORDON documentation

[Project overview](../README.md) · [Reproduction protocol](protocol.md) · [Validation](validation.md) · [Contribution guide](../CONTRIBUTING.md)

Choose an entry point based on what you want to check. The [architecture map](architecture.md) links manuscript equations, source modules and tests.

## Start with an observable result

| Question | Starting point | Evidence |
|---|---|---|
| Can I verify a saved flight without model weights? | [Replay and simulation](world.md) | [S6 actions](../examples/results/full/actions.jsonl) and [verification](../examples/results/full/verification.json) |
| What changes when a component is removed? | [Ablation definitions](ablations.md) | [S6 episode records](../examples/case/ablation/episodes.csv) |
| How does the controller handle a malformed model output? | [Language baseline contracts](llm_baselines.md) | [Rejected waypoint](../examples/inference/paths15/llm_waypoints.json) |
| Does a calibrated magnitude cover the required level? | [Calibration and search](calibration.md) | [Per-class estimates](../examples/results/splits/table8.csv) and [search exceptions](../examples/results/oracle_check/deviations.csv) |
| Where did the values in a figure come from? | [Figure guide](figures.md) and [table guide](tables.md) | [Manuscript provenance](../examples/reported/provenance.json) and [simulation provenance](../examples/case/provenance.json) |

## Follow the control loop

![The language and control clocks meet at a time-aware directive store and a bounded geometric compiler](assets/architecture.svg)

| Stage | Technical guide | Source |
|---|---|---|
| Synthetic dynamics, observations and contact detection | [World and mission scoring](world.md) | [Simulator](../cordon/simulation/) |
| Entity ordering, token paths and magnitude distributions | [Language interface](language.md) | [Decoder](../cordon/language/decoder.py) |
| Local model loading, precision, quantization and auditing | [Qwen inference](qwen.md) | [Transformers backend](../cordon/language/transformers_backend.py) |
| Class-specific factors and held-out coverage | [Conformal calibration](calibration.md) | [Calibration](../cordon/calibration/) |
| Deadline selection, service slots, merging and expiry | [Parallel cognition](cognition.md) | [Runtime](../cordon/cognition/) |
| Physical floors, caps, gates and soft constraint reduction | [Buffer geometry](geometry.md) | [Compiler](../cordon/geometry/compiler.py) |
| Mission reference, MPC, HOCBF and solver recovery | [Controller](control.md) | [Navigation](../cordon/navigation/) and [control](../cordon/control/) |

## Reproduce a comparison

1. Read the [protocol](protocol.md) and [CLI and metrics reference](experiments.md). Check the planned episode count before starting a large run.
2. Inspect the [learned controllers](learned.md) and [four language baselines](llm_baselines.md). Their observation and action interfaces determine what each method can change.
3. Select the [ablation switches](ablations.md) and confirm that the seeds match in the corresponding [study designs](../configs/studies/).
4. Inspect the resulting [tables](tables.md) and [figures](figures.md). Read the [current validation record](validation.md) and [version 1 archive](results.md) before comparing releases.

The three local HTML indexes are [manuscript redraws](../examples/reported/index.html), [short checks](../examples/smoke/index.html), and the [two-vehicle study](../examples/case/index.html). Download the repository and open each index in a browser so it can resolve the neighboring images and tables.
