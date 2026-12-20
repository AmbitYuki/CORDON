# Validation record for version 2.0

[Repository](../README.md) · [Protocol](protocol.md) · [Verification summary](../examples/verification.json) · [Earlier archive](results.md)

A reader can check three claims independently. The repository can regenerate all manuscript tables from the supplied aggregates. It can execute a reduced closed-loop comparison with learned controllers and a language surrogate. It can also load two pretrained Qwen checkpoints and trace real replies through the controller. Each claim has its own inputs and verification procedure.

## Evidence inventory

| Evidence | Input | What was checked | Boundary |
|---|---|---|---|
| [Manuscript redraws](../examples/reported/provenance.json) | 311 normalized rows from Tables 1–14 | 11 figure pairs, 14 table sets, and exported cell values | No original per-episode data |
| [Short simulations](../examples/smoke/provenance.json) | Surrogate, 96 training steps per learned method | 149 episodes, 9 tables and 10 figures | Deliberate time limits of 1–5 s |
| [Two-vehicle study](../examples/case/provenance.json) | Surrogate, 2,048 training steps per learned method | 48 main episodes and 18 ablation episodes | One seed per condition |
| [Pretrained inference](../examples/inference/) | Local 0.5B and 1.5B Qwen weights | Token distributions, raw responses, validation, and action replay | Short CPU probes, all roles sharing one checkpoint per test |
| [Eight-vehicle flight](../examples/results/full/summary.json) | Version 1 surrogate, full controller settings | 1,243 ticks and 623 saved frames | A single reconstructed S6 layout |

These sources have different populations, budgets and purposes. Keep their estimates separate when reporting means, uncertainty or significance.

## Verify the packaged evidence

After installing the dependencies, run from the repository root.

```bash
python scripts/verify_docs.py
python scripts/verify_bundle.py
python scripts/verify_artifacts.py
python -m pytest -q
python -m ruff check cordon scripts tests reproduce.py
python -m ruff format --check cordon scripts tests reproduce.py
```

- [Documentation verification](../scripts/verify_docs.py) checks local links, heading anchors, image alternatives, Markdown fences and browser entry points across the guides and example reports.
- [Bundle verification](../scripts/verify_bundle.py) matches the numerical CSV exports to their data sources, checks trial and experiment identities, recomputes grouped summaries from the 215 evaluation records, verifies the two onboard distributions and replays the 40-tick flight.
- [Archive verification](../scripts/verify_artifacts.py) uses the historical manifests, reintegrates the four version 1 flights and recomputes calibration results. The historical hashes establish consistency with the archived trial records. Software revisions can change a newly simulated trajectory.
- The [test suite](../tests/) covers decoding, scheduling, geometry, solvers, learned policies, aggregation, rendering and recovery. The full suite needs the optional model dependencies. Small, randomly initialized models in integration tests exercise software behavior. Pretrained probes are documented separately below.

### Inspect one result end to end

The [S6 trial](../examples/case/ablation/trials/S6-cordon-none-n2-7.json) stores the measured minimum clearance under `row.dmin`. Its `digest` identifies the [experiment manifest](../examples/case/ablation/manifest.json). [Aggregation](../cordon/experiments/statistics.py) maps the field to `dmin_m` in the [summary](../examples/case/ablation/summary.csv), and [Table 6](../examples/case/tables/table06.md) formats the result. This small check follows the same value across all three records.

```python
import csv
import json
from math import isclose
from pathlib import Path

root = Path("examples/case")
trial = json.loads((root / "ablation/trials/S6-cordon-none-n2-7.json").read_text())
manifest = json.loads((root / "ablation/manifest.json").read_text())
assert trial["digest"] == manifest["digest"]
with (root / "tables/table06.csv").open(encoding="utf-8", newline="") as stream:
    cell = next(row for row in csv.DictReader(stream) if row["variant"] == "cordon")
assert cell["source"] == "simulation"
assert isclose(float(cell["dmin_m"]), trial["row"]["dmin"])
assert cell["dmin_m_sd"] == ""
```

The final two assertions are specific to the one-trial design. The full protocol averages within seed groups before estimating variation between them.

## Pretrained model probes

The recorded CPU environment used Python 3.12.16, PyTorch 2.8.0 and Transformers 4.57.3. See [numerical dependencies](../requirements-tested.txt) and [inference dependencies](../requirements-models-tested.txt). Elapsed time depends on hardware, thread settings and other load. The logs separate model loading, inference and simulated service time.

| Checkpoint | CPU precision | Immutable revision | Trace |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | FP32 | `7ae557604adf67be50417f59c2c2f167def9a775` | [Four roles](../examples/inference/qwen05.json) |
| Qwen2.5-1.5B-Instruct | BF16 | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | [Onboard reflex](../examples/inference/qwen15.json) |

![Conditional probability of each admissible magnitude for the same approaching intruder](assets/qwen_probe.png)

Both onboard requests use the same system message and serialized intruder scene. Both checkpoints select `CLIMB`. The modes agree at 3.0, but the conditional probability of that magnitude changes from 90.30% to 49.22%. Both size and precision vary between the two runs. The estimates characterize one prompt under constrained decoding. Rebuild this plot with `python scripts/probe_figure.py`.

### Closed-loop check

A [single UAV in S3](../examples/inference/flight/summary.json) received a valid global directive from the 0.5B checkpoint. Its buffer estimates entered calibration, compilation and planning. The flight deliberately stops after 2 s at 20 Hz. [Independent integration](../examples/inference/flight/verification.json) of all 40 actions recovered the 21 recorded frames with zero maximum position error. The demo uses the fixed Table 8 coefficients and does not estimate coverage for this model. Inspect the [dispatch and reply log](../examples/inference/flight/events.jsonl) or open the [replay](../examples/inference/flight/replay.html) locally.

### Which replies were accepted?

Each of the following checks ran for 3.3 s on the same one-vehicle S3 layout. Each cell gives accepted replies divided by completed model jobs. A job can require multiple generation attempts. The denominator is especially important in the final row.

| Branch | [0.5B](../examples/inference/paths/summary.csv) | [1.5B](../examples/inference/paths15/summary.csv) | Observed behavior |
|---|---:|---:|---|
| LLM-Waypoints | 0 / 1 | 0 / 1 | The first model emitted Markdown fences. The second missed the specified route target. |
| SemFilter-LLM | 0 / 1 | 0 / 1 | Both reused an example entity, `B0`, absent from this scene. |
| UAVGENT* | 0 / 1 | 1 / 1 | Only the second model returned a valid bare JSON parameter record. |
| LLM2Swarm* | 2 / 2 | 2 / 2 | Both local decisions from each model reached control. |
| CORDON | 1 / 1 | 1 / 1 | Constrained records passed the ID, type and value checks. |
| Without grammar constraints | 0 / 1 | 0 / 1 | Both models used the corrective retry. Each job produced two invalid attempts. |

Maximum replay position error was zero on all twelve paths. Examine the [1.5B waypoint reply](../examples/inference/paths15/llm_waypoints.json) and [0.5B retry](../examples/inference/paths/no_grammar.json). The `last_audit` object describes only the most recent generation. The `replies` array records completed jobs. A generation can pass low-level parsing yet fail a semantic constraint. Use `replies[].accepted` and its rejection reason to determine whether a directive took effect.

After preparing the [local checkpoints](qwen.md), reproduce the checks with the following commands.

```bash
python scripts/check_language_paths.py --out runs/paths05
python scripts/check_language_paths.py --config configs/qwen_15_cpu.toml --out runs/paths15
```

## Reduced-budget training and simulation

The `smoke` profile exercised all fleet sizes, fault conditions, ablation rows and sixteen risk combinations. Its intentional timeouts are a poor measure of mission performance. The `case` profile kept the 120 s time limit and used two vehicles, seed 7 and the surrogate. All 48 [main trials](../examples/case/main/episodes.csv) and 18 [ablation trials](../examples/case/ablation/episodes.csv) succeeded without a collision. This sample has no variation in success rate.

| S6 condition | Arrival (s) | Minimum clearance (m) | Filter corrections | Dispatches |
|---|---:|---:|---:|---:|
| Full CORDON | 24.10 | 0.575 | 40 | 23 |
| Without floor dominance | 24.05 | 0.405 | 66 | 23 |
| Without the filter | 24.00 | 0.571 | 0 | 22 |
| Without dominance or the filter | 26.55 | 0.080 | 0 | 26 |
| Without the analytic hedge | 21.75 | 0.493 | 75 | 28 |

Disabling the filter makes the correction count zero by definition. Dispatch counts can differ even under paired initialization because trajectories change which events the fleet encounters. The reduced study has one sample per condition and supports no significance claim.

On 600 held-out planar encounters in `case`, coverage was 86.33% for mode decoding, 89.83% for the unscaled quantile and 94.67% after conformal scaling. The [class breakdown](../examples/case/tables/table08.csv) measures the surrogate under the simplified oracle.

## Reproduction limits

Both reduced profiles passed checkpoint recovery checks. The artifact includes training settings and logs. Keep the binary checkpoints in your own `runs/<profile>/checkpoints/` directory to resume learning. Model weights and trained policy binaries are excluded from the repository.

The CPU validation did not run the 32B global model, 7B remote model, 3B local baseline, NF4 quantization, Llama comparisons, multi-GPU execution or full training budgets. The [full plan](protocol.md) describes the remaining computation. Physical deployment would also require independent assessment of sensing, latency, model mismatch and actuator limits.
