# Reproducing and auditing the figures

[Repository](../README.md) · [Table definitions](tables.md) · [Rendering code](../cordon/reporting/figures/) · [Reference exports](../examples/reported/figures/)

Figures 1–9 visualize aggregate measurements. Figures 10 and 11 reconstruct the two worked examples in Appendix E. The implementation preserves the units, estimands, and panel structure of the manuscript while redrawing the graphics from numeric inputs. For example, Figure 3 uses horizontal point estimates and whiskers so that the logarithmic time axis remains legible.

## Generate the complete reference set

After installing the project, run this command from the repository root.

```bash
python -m cordon.paper --reported --out runs/reported
```

Open `runs/reported/index.html` to inspect the figures alongside their source tables. The [reference manifest](../examples/reported/provenance.json) shows the expected output inventory. Generating these files needs neither model weights nor the original PDF. The renderer uses Matplotlib's Agg canvas, embedded fonts, and no external LaTeX installation.

To produce just the plots, call the renderer directly.

```python
from pathlib import Path

from cordon.reporting.figures import render_figures
from cordon.reporting.tables import reported_tables

rows = reported_tables()
out = Path("runs/figures/reported")
paths = render_figures(rows, out, source="reported")
assert len(paths) == 22
print("\n".join(map(str, paths)))
```

Each figure has a 155 DPI PNG for on-screen viewing and a vector PDF with embedded TrueType fonts. Filenames run from `fig01.png` and `fig01.pdf` through `fig11.png` and `fig11.pdf`. The function returns the paths written by this call. Use separate output directories for separate studies. Existing files with matching names are replaced, and files for skipped figures can remain from an earlier call.

### Identify the source before comparing results

| Figure badge | Input | Interpretation |
|---|---|---|
| PAPER-REPORTED DATA | [Transcribed aggregates](../cordon/reporting/tables/data/) | Check manuscript values and plotting logic. No local measurements enter these plots. |
| SIMULATION | Observed summaries for a local study | Interpret the estimates alongside its model configuration, seeds, and sample counts. |
| SMOKE TEST / SIMULATION | Short integration run | Check the execution path, outputs, and missing-data handling. The shortened horizon can prevent task completion. |
| SCHEMATIC / APPENDIX E | [Worked example](../cordon/experiments/audit.py) and illustrative event times | Trace an algorithmic decision independently of the local run. |

The Python caller supplies `source`. The command-line publisher reads the study metadata when rendering a simulation. Neither path measures inference latency during plotting. For a comparison of model backends, retain the backend identifier, weights, configuration, seed groups, and episode counts with the figures. Asterisks on UAVGENT* and LLM2Swarm* follow the manuscript's convention for adapted baselines.

## Trace a figure to the corresponding measurement

![Reference Figure 6. Success versus travel time, with clearance encoded by bubble area, and paired gains by scenario.](../examples/reported/figures/fig06.png)

*Figure 6, manuscript aggregates.* Panel A combines [Table 4](../examples/reported/tables/table04.md) and [Table 5](../examples/reported/tables/table05.md). Panel B subtracts UAVGENT* success from CORDON success in the same scenario. For Mixed, $90.5 - 63.0 = 27.5$ percentage points. The two success rates share a denominator convention. Travel time is conditional on success and therefore describes a different subset of episodes for each method.

| Figure | Required input | How to read the panels |
|---|---|---|
| [1](../examples/reported/figures/fig01.pdf) | Table 4 | Success and collision rates by scenario and on average. Green labels give the CORDON means. |
| [2](../examples/reported/figures/fig02.pdf) | Table 6 | Each row is one Mixed ablation. The dashed line marks the full model. A horizontal segment connects each estimate to that reference. |
| [3](../examples/reported/figures/fig03.pdf) | Table 7 or 11 | A shows time to first protection on a log scale. B shows minimum event clearance. C shows dispatch shares with the deadline beneath each event label. For simulations, the deadline averages within-group medians. |
| [4](../examples/reported/figures/fig04.pdf) | Table 8, plus Table 14 for B | A compares class coverage to 90%. B compares empirical and nominal coverage. C shows raw calibration factors before the no-shrink rule. |
| [5](../examples/reported/figures/fig05.pdf) | Table 12 | The horizontal axis gives swarm size. A–B compare success and collision rates, C gives calls per episode, and D compares planning and filtering time per vehicle to a 50 ms period. |
| [6](../examples/reported/figures/fig06.pdf) | Tables 4 and 5 | A maps conditional mean travel time, mean success, and mean minimum clearance to horizontal position, vertical position, and bubble area. B gives within-scenario gains in percentage points. |
| [7](../examples/reported/figures/fig07.pdf) | Table 9 | Collision rate precedes success rate. Conditions cover the unmodified system, shrinking, injection, corruption, latency, and outage, followed by the average. |
| [8](../examples/reported/figures/fig08.pdf) | Table 13 | A–B compare CORDON and SemFilter-LLM. C shows the unconstrained decoding diagnostic and CORDON deadline misses. Model pairs list deliberative size first and reflex size second. |
| [9](../examples/reported/figures/fig09.pdf) | Table 14 | Rows index miscoverage $\alpha$, columns index quantile tail probability $\epsilon$. Each panel uses its own color range. The outline marks $\alpha=\epsilon=0.10$ if present. |
| [10](../examples/reported/figures/fig10.pdf) | Appendix E | Follow a single intruder through serialization, constrained decoding, quantile selection, calibration, geometric compilation, and the seven-stage audit. |
| [11](../examples/reported/figures/fig11.pdf) | Appendix E | Read the three response tiers against their deadline and inspect the merged directive at 1.8 s. The on-board reflex remains on standby in this example. |

### Missing observations and uncertainty

The renderer accepts `dict[int, list[dict]]` keyed by [table number](../cordon/reporting/tables/catalog.py). JSON objects use string keys, so restore integer keys with `{int(k): v for k, v in payload.items()}` when needed. A rate of 90% enters a `_pct` column as `90.0`. The two risk parameters are probabilities, so 10% enters `alpha` or `epsilon` as `0.1`. The factor `q_hat` is dimensionless.

- An absent or empty prerequisite table suppresses the corresponding statistical figure. Figure 3 accepts either of its two tables, and Figure 4 can render without panel B data. The two Appendix E figures always render when the Python function is called.
- In Figure 6A, explicit `avg` rows take priority. If a table has no average row for a method, a fallback mean requires all six scenario values for that metric. A missing coordinate or bubble area excludes the method from that panel. Failed episodes never acquire a fictitious arrival time.
- Colored strokes at a bar chart's baseline indicate a measured zero. Dashes or missing-data labels indicate unavailable values. Logarithmic panels can display only positive measurements.
- Where supplied, `_sd` columns provide the standard deviations for whiskers or bands in Figures 1–5, 7, and 8. These intervals show dispersion. Figure 4B uses a different convention. At each fixed $\alpha$, the dot averages empirical coverage over $\epsilon$, the vertical bar spans its minimum and maximum, and shading covers one percentage point on either side of ideal calibration.

The [smoke manifest](../examples/smoke/provenance.json) is an example of a partial study. It omits Figure 8 because the run contains no backbone comparison. To replot a completed study without running new episodes, use `python -m cordon.paper --render-only --out runs/smoke` after creating that study.

## Two independent numerical checks

### Figure 10 quantile selection and geometric bounds

![Figure 10. A worked example of the probability law, calibrated magnitude, and horizontal projection of the floor, compiled buffer and cap.](../examples/reported/figures/fig10.png)

The illustrative probability mass function in `worked_example()` matches the mode and quantile reported in Appendix E. The mode is 1.7, and 1.9 is the first lattice value at which the CDF reaches 0.90. Multiplying by the intruder factor of 1.19 from Table 8 yields 2.261. Heading-aligned stretching and clipping give axis multipliers of 3.00, 2.261, and 2.261. Check the quantile and both positive-semidefinite matrix differences directly.

```python
import numpy as np

from cordon.experiments.audit import worked_example

example = worked_example()
cdf = np.cumsum(example["law"])
idx = np.searchsorted(cdf, 0.9, side="left")
assert example["lattice"][idx] == example["quantile"]
np.testing.assert_allclose(example["calibrated"], 2.261)
np.testing.assert_allclose(example["axis_multipliers"], [3.0, 2.261, 2.261])
for left, right in [("compiled", "floor"), ("cap", "compiled")]:
    gap = example[left] - example[right]
    assert np.linalg.eigvalsh(gap).min() >= -1e-9
```

Panel D shows the orthogonal projection of each ellipsoid onto the horizontal plane. For a shape matrix $Q$, the upper-left $2\times2$ block gives the projected shape. Its eigenvectors set the orientation and the square roots of its eigenvalues give the semiaxis lengths. The arrow follows the intruder's velocity. The geometry, probability masses, and illustrative oracle magnitude of 2.20 describe one example. Use independent [calibration data](calibration.md) to estimate coverage.

### Figure 11 deadlines and authority decay

A time to collision of 1.2 s yields an 820 ms budget under the example runtime settings. The analytic hedge becomes active at 60 ms, remote reflex at 421 ms, and the deliberative reply at 1,710 ms. The late reply can still contribute context. The one-second reflex directive expires at 1.421 s. With a two-second decay constant, its remaining authority at 1.8 s is

$$
\xi_{\mathrm{reflex}}(1.8)=\exp\left(-\frac{1.800-1.421}{2}\right)\approx0.83.
$$

The step trace summarizes when each source adds protection. The [merge implementation](cognition.md) keeps buffers from multiple sources, takes the minimum speed cap and maximum altitude floor, and chooses a route hint using the directive key. Use the actual inference records of a [Qwen run](qwen.md) for latency analysis.

## Regression tests

```bash
python -m pytest -q tests/test_figures.py
```

The tests exercise all eleven renderers, absent events, zero successes, undefined clearance, a one-cell grid, and missing deviations. They also check file signatures, input immutability, restoration of Matplotlib settings, and numerical labels in the worked examples.
