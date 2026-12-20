# Reconstructing the paper tables

[Repository](../README.md) · [Schema](../cordon/reporting/tables/catalog.py) · [Aggregation code](../cordon/reporting/tables/observed.py) · [Reference data](../cordon/reporting/tables/data/) · [Figures](figures.md)

The reference transcription of *CORDON: Language-Authored Semantic Buffers and Parallel Cognition for Safe LLM-Supervised UAV Swarms* contains **311 rows across 14 tables**, including **821 mean–standard deviation pairs**. It preserves the reported averages, undefined entries, measured zeros, and design parameters. The available aggregates support numerical cross-checks and redrawing. Recovering paired samples, trajectories, or significance tests would require the original episode records.

For a local experiment, the publisher reads the completed study directories. It never substitutes manuscript values for missing observations. Start with [reported Table 4](../examples/reported/tables/table04.md) and [smoke Table 4](../examples/smoke/tables/table04.md) to see how the same layout distinguishes the two sources.

## Generate and inspect a report

Run the commands from the repository root after installation. The first produces the manuscript reference set. The second runs an abbreviated integration study. The third rebuilds the smoke report from saved records without rerunning the study.

```bash
python -m cordon.paper --reported --out runs/reported
python -m cordon.paper --profile smoke --out runs/smoke
python -m cordon.paper --render-only --out runs/smoke
```

Keep the reported and simulated results in separate directories. Each report contains an `index.html` gallery and a `provenance.json` inventory of the actual tables, row counts, figures, and generated files. The [reference manifest](../examples/reported/provenance.json) and [smoke manifest](../examples/smoke/provenance.json) show how the inventory changes with the available observations.

| Export | Intended use | Missing value |
|---|---|---|
| [table04.csv](../examples/reported/tables/table04.csv) | Numeric analysis at stored precision, one row per method and scenario | Empty field |
| [table04.md](../examples/reported/tables/table04.md) | GitHub preview with separate metric panels and within-column ranks | Em dash |
| [table04.tex](../examples/reported/tables/table04.tex) | A width-aware LaTeX float suitable for a two-column manuscript | Em dash |

The CSV begins with a `source` column. Markdown and LaTeX identify the source beneath the heading or in the caption.

| Source | Evidence | Appropriate use |
|---|---|---|
| `reported` | Transcribed values from manuscript Tables 1–14 | Reconstruct manuscript aggregates and check consistency. |
| `smoke` | A short flight horizon and reduced training budget | Exercise the simulator, interfaces, logs, and report generator. Many episodes can time out. |
| `simulation` | Locally completed calibration or flight measurements beyond the smoke profile | Analyze the actual configuration, backend, seed groups, and sample size. |

The `simulation` label alone does not establish that a Qwen model ran. Check the `backend` field of `provenance.json`, the model settings under `inputs.config.model` in `run.json`, and the relevant `weights.json` and inference statistics. For a backbone sweep, also inspect each model's own directory. See the [Qwen guide](qwen.md) for the inference workflow.

## Data lineage by table

The row counts below apply to the reference transcription. Follow a table number to its rendered Markdown. Paths in the rightmost column are relative to the study root.

| Table | Row key | Rows | Evidence used by the publisher |
|---|---|---:|---|
| [1](../examples/reported/tables/table01.md) | Symbol | 16 | Manuscript notation, parameter meanings, and defaults |
| [2](../examples/reported/tables/table02.md) | Directive component | 5 | Manuscript domains, merge rules, and planning constraints |
| [3](../examples/reported/tables/table03.md) | Scenario | 6 | Manuscript scene composition and randomization ranges |
| [4](../examples/reported/tables/table04.md) | Method × scenario | 56 | `main/summary.json` and `main/episodes.csv` for mission success and collision rates |
| [5](../examples/reported/tables/table05.md) | Method × scenario | 56 | The same main-study records for minimum clearance and time to goal conditional on success |
| [6](../examples/reported/tables/table06.md) | Ablation | 18 | `ablation/summary.json` |
| [7](../examples/reported/tables/table07.md) | Method × event type | 30 | `events/event_details.csv` |
| [8](../examples/reported/tables/table08.md) | Entity class × decoding mode | 21 | `splits/table8.csv` |
| [9](../examples/reported/tables/table09.md) | Method × fault | 49 | `faults/summary.json` and `faults/episodes.csv` |
| [10](../examples/reported/tables/table10.md) | Endpoint × model | 8 | Manuscript latency profiles, throughput, and class-specific reliability |
| [11](../examples/reported/tables/table11.md) | Event type | 5 | Full CORDON dispatch records in `events/event_details.csv` |
| [12](../examples/reported/tables/table12.md) | Swarm size × method | 15 | `scale/summary.json` |
| [13](../examples/reported/tables/table13.md) | Model pair × method | 10 | `model.json`, `study/summary.json`, and `splits/table8.csv` under each `backbones/*/` directory |
| [14](../examples/reported/tables/table14.md) | Miscoverage $\alpha$ × quantile tail probability $\epsilon$ | 16 | `splits/sensitivity.csv` and `sensitivity/aXX_eYY/summary.json` |

Tables 1–3 and 10 are available only under `reported`. The class-specific reliability columns in Table 10 would require separate validation data beyond an inference timing trace. The remaining tables appear when the relevant stages produce observations. An omitted backbone study leaves Table 13 absent. A calibration-only study can populate Table 14 coverage while leaving success and path inefficiency blank.

## Aggregation protocol

A suffix of `_sd` denotes the sample standard deviation where defined. For instance, `sr_pct=94.2` and `sr_pct_sd=1.0` give 94.2% mean success and a dispersion of 1.0 percentage point. Rate columns use a 0–100 scale. The risk parameters `alpha` and `epsilon` are probabilities, and `q_hat` is dimensionless. Suffixes `_ms`, `_s`, and `_m` denote milliseconds, seconds, and meters.

### Main experiments, faults, and ablations

The [study summarizer](../cordon/experiments/statistics.py) first computes condition means within `seed_group`. It then weights the available groups equally. Tables 4, 5, and 9 read the condition summaries and use episode records to reconstruct within-group averages across scenarios or faults. This preserves the dependence between conditions when estimating the dispersion of the average.

For a fixed method and metric, let $m_{sc}$ be the mean of the defined episodes in seed group $s$ under condition $c$. Let $C_s$ contain the conditions with a defined value for that metric. With $S$ contributing seed groups, the reported statistics are

$$
a_s=\frac{1}{|C_s|}\sum_{c\in C_s}m_{sc},
\qquad
\bar a=\frac{1}{S}\sum_{s=1}^S a_s,
\qquad
\operatorname{SD}(a)=\sqrt{\frac{\sum_{s=1}^S(a_s-\bar a)^2}{S-1}}.
$$

The horizontal average requires at least two conditions for a method. Each contributing seed group must have episode records for every expected condition. The metric itself may be undefined in a recorded condition. For example, a condition with no successful episode contributes no time-to-goal value. An SD requires at least two contributing groups. A summary without episode records can still supply condition estimates, but the publisher cannot reconstruct the paired average from those marginal estimates alone.

Table 6 uses PI for path inefficiency, DMR for the fraction of model directives that missed their deadline, and FV for floor violations per episode. With only the analytic hedge and no model directives, DMR is undefined.

### Event response and dispatch

The event analysis uses `gust_entry`, `intruder`, `cut_in`, `gate_queue`, and `link_loss`. It takes link losses from `fault=outage` and the other four types from `fault=none`. This selection prevents the outage condition from duplicating nominal event observations.

- **Table 7** reads `protect_ms` as the time to first effective protection and `model_ms` as the time to the first effective model directive. An absent response remains missing. The event window supplies `dmin_m`. Each seed group first averages events within each type. The aggregate then weights observed types equally within the group, allowing a type to be absent in a particular group.
- **Table 11** uses only full CORDON. Within each event type and seed group, it takes the median of the available `budget_ms` values and computes dispatch shares for remote reflex, on-board reflex, deliberative, and hedge-only execution. An empty endpoint counts as hedge-only. The final deadline is the mean of those medians. Shares average across groups and sum to 100% before rounding.

### Calibration, scaling, and backbone comparisons

- **Table 8** reads the [independent split summaries](calibration.md). Only conformal decoding has a calibration factor. Unbounded means or factors become empty cells in the presentation table. Inspect `infinite_predictions` and `unattainable` in the raw `splits/table8.csv` before interpreting a missing value.
- **Table 12** counts calls per episode. Full CORDON additionally reports measured per-vehicle planner and filter times. The other methods contribute success, collision, and call counts.
- **Table 13** identifies each model pair by `model.json`'s `label`. The full method contributes success, collisions, and DMR. The `no_grammar` variant supplies the unconstrained invalid-record rate. Where generation counts are available, this rate pools invalid and generated replies within the seed group before averaging groups. The `overall` conformal row supplies coverage. SemFilter-LLM contributes only success and collisions.
- **Table 14** joins the held-out coverage grid to separate closed-loop runs. The join key rounds each probability multiplied by 100. For $\alpha=0.02$ and $\epsilon=0.05$, the flight summary is `sensitivity/a02_e05/summary.json`. A measured coverage value alone supplies no evidence about mission success or path inefficiency.

### Ranks and precision

Tables 4, 5, 6, 7, and 9 rank displayed means within comparable columns. Bold indicates the best value, and an underline indicates the second distinct value. Higher success and greater minimum clearance rank first. Lower values rank first for the other compared metrics. Ties share a rank, missing observations remain unranked, and a column with one distinct observed value receives no emphasis. These ranks describe displayed values only. Use the CSV for numerical analysis.

## Programmatic export

The first call below writes two manuscript tables. The second uses the included smoke run, so it can be executed without training or downloading a model.

```python
from pathlib import Path

from cordon.reporting.tables import observed_tables, render_tables, reported_tables

paper = reported_tables()
reference = render_tables({4: paper[4], 6: paper[6]}, Path("runs/reference-tables"), "reported")
assert len(reference) == 6

run = observed_tables(Path("examples/smoke"))
observed = render_tables(run, Path("runs/check-tables"), "smoke")
assert len(observed) == 3 * len(run)
```

`reported_tables()` returns fresh records on each call. `observed_tables(root)` reads only that study's completed artifacts. `render_tables` takes a mapping of integer table numbers to lists of rows and returns the paths it wrote. It checks for duplicate or incomplete row keys, standard deviations without means, negative deviations, nonfinite measurements, and conflicting source declarations.

## Include selected tables in LaTeX

The generated floats use `booktabs`, `graphicx`, and the `table*` environment. LaTeX assigns local table numbers in document order. The caption retains the manuscript number for cross-reference. Compile this example relative to the repository root after generating `runs/reported`.

```tex
\documentclass{article}
\usepackage{booktabs,graphicx}
\begin{document}
\input{runs/reported/tables/table04.tex}
\input{runs/reported/tables/table06.tex}
\end{document}
```

## Regression tests

```bash
python -m pytest -q tests/test_tables.py tests/test_tables_observed.py
```

These tests cover transcription counts, cross-table consistency, matched seed groups, dispatch shares, risk-grid joins, missing observations, and all three export formats.
