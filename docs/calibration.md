# Calibrating buffer magnitudes against closed-loop rollouts

[Repository](../README.md) · [Calibration source](../cordon/calibration/) · [Geometry](geometry.md) · [Reference Table 8](../examples/reported/tables/table08.md) · [Split runner](../cordon/paper/splits.py)

**The calibrated quantity is the magnitude of a proposed buffer.** Coverage asks how often the prediction reaches the smallest candidate that passes a prescribed clearance test. A flight can maintain positive clearance while hovering, timing out, or repeatedly invoking controller fallback. Report mission success, deadline misses, minimum clearance, and solver status separately.

For a quick audit, use the [saved exhaustive run](../examples/results/enumerated/report.json) and the [search comparison](#audit-the-search-assumption) below. To generate new labels, choose a closed-loop protocol first. The planar probes make large parameter sweeps economical. The three-dimensional oracle tests a selected proposal with the mission planner and controller.

## From a slot distribution to a class-specific factor

Equations (12)–(15) in Appendix A.2 separate quantile decoding, closed-loop labeling, and split conformal calibration. The distinction matters because two independent risk parameters enter the calculation.

| Parameter | Role | What changes when it decreases |
|---|---|---|
| $\epsilon$ | Tail probability of the model's magnitude distribution | The decoder moves to a higher or equal quantile. Calibration scores must be recomputed. |
| $\alpha$ | Target class-conditional miscoverage | The selected score moves to a higher or equal rank, potentially the infinite endpoint. |

### 1. Read the discrete quantile

The decoder returns probabilities $\pi_k$ on 21 legal values $\mathcal L=\{1.0,1.1,\ldots,3.0\}$. The prediction is the first lattice value whose cumulative mass reaches $1-\epsilon$.

$$
\hat\lambda=\min\left\{\ell\in\mathcal L \ \middle|\ \sum_{\lambda_k\leq\ell}\pi_k\geq1-\epsilon\right\}.
$$

The mode baseline selects the most probable lattice value. A tie goes to the smaller magnitude because the lattice is ordered and the implementation takes the first maximum.

### 2. Label the encounter

Fix the proposal's remaining fields and evaluate candidate magnitude $\ell$ on the same noise realizations. For scene $j$, let $d_{j,r,k,t}(\ell)$ denote signed clearance in rollout $r$ for the relevant contact pair or exposure criterion $k$ at time $t$. An exhaustive search returns

$$
\lambda_j^\star=\min\left\{\ell\in\mathcal L \ \middle|\ \min_{r,k,t}d_{j,r,k,t}(\ell)\geq0\right\},
\qquad \min\varnothing=+\infty.
$$

All noisy rollouts of one initial condition produce **one** calibration label. The result depends on the controller, horizon, disturbance model, and contact definition. The usual correctness argument for binary search also assumes that the pass predicate is monotone.

### 3. Fit on the calibration partition

For class $c$, sort the $n_c$ scores $s_j=\lambda_j^\star/\hat\lambda_j$ in ascending order. Use the one-based rank

$$
r_c=\left\lceil(n_c+1)(1-\alpha)\right\rceil,\qquad
\hat q_c=\begin{cases}
s_{(r_c)} & r_c\le n_c,\\
+\infty & r_c>n_c.
\end{cases}
$$

At inference, $\lambda_{\mathrm{cal}}=\hat\lambda\max(1,\hat q_c)$. The [compiler](../cordon/geometry/ellipsoids.py) then applies axis-specific scaling and clipping. For $n_c=200$ and $\alpha=0.10$, the selected rank is 181. Small calibration sets can force an infinite factor even when every sampled scene has a finite oracle.

The [Figure 10 example](figures.md#figure-10-quantile-selection-and-geometric-bounds) uses a mode of 1.7, a quantile of 1.9, and an intruder factor of 1.19. The unrounded magnitude is 2.261. The long-axis multiplier reaches $\min(3,1.6\times2.261)=3$. The reconstructed probability vector satisfies the reported mode and quantile. The manuscript does not specify every slot probability.

`fit` stores the raw factors, including values below one. The no-shrink rule applies when the prediction is used. A direct `Calibrator` call defaults an unspecified class factor to one. In contrast, `evaluate` requires factors for every class in the evaluation set, and the [project configuration](../cordon/config.py) requires all six classes in a custom factor file. The bundled Table 8 factors support illustration of the manuscript calculation. Refit on the selected backend and encounter distribution for a new evaluation.

## Choose a labeling protocol

| Property | [Batched probes](../cordon/calibration/probes.py) | [SceneOracle](../cordon/calibration/scene.py) |
|---|---|---|
| Scene | One planar encounter and one controlled direction | A supplied three-dimensional `Scene` with all goal-directed UAVs advancing synchronously |
| Optimization | Fixed avoidance side, one constant-acceleration decision per receding horizon | `Mission`, `Compiler`, and `Controller.plan` called each tick |
| Default prediction horizon | 4 steps of 0.1 s | 20 steps of 0.1 s |
| Default rollout | 3.6 s | Up to 4 s, configurable, with early termination on success or collision |
| Clearance | Signed distance from relative-motion segments to a spherical boundary, with gate and gust conventions below | `World` contact tests for physical entities, peers, and gate rims |
| Computation | Vectorized across encounters and noise realizations | Separate control runs per candidate and noise realization |
| Interpretation | A reproduction protocol with its own scene distribution and dynamics | An audit of a particular scene. Custom ground vehicles and intruders follow their supplied initial velocities. |

Both protocols freeze the original probability law, shape, frame, tier, and constraint mode. The selected proposal stays active for the rollout. Neither procedure calls the model again while sweeping candidates or simulates message expiry. The planar optimizer updates the relative state each tick using the fixed shape for that candidate. The 3D path recompiles against each new observation. Both omit HOCBF post-processing by default. The 3D path can enable it for a separate study. Fit and report these protocols separately because they define different targets.

### Planar encounter dynamics

For an ordinary encounter, align $x$ with the initial relative velocity and choose the horizontal perpendicular as $y$. Forward velocity is constant. Each tick optimizes a single lateral acceleration $u$ over prediction times $h$, with $b_h=h^2/2$. For reference velocity $v_{\mathrm{ref}}$ and current nominal lateral position $r$, the tracking reference at horizon $h$ is $r_h=r+h v_{\mathrm{ref}}$. The objective is

$$
J(u)=\sum_h\left[(y+v_yh+b_hu-r_h)^2
+0.2(v_y+hu-v_{\mathrm{ref}})^2\right]+0.04u^2.
$$

The scalar quadratic admits a closed-form minimum. Restrict the compiled precision matrix $Q^{-1}$ to the encounter plane, obtaining the boundary $ax^2+2bxy+cy^2=1$. For a nonnegative discriminant, the chosen positive-side boundary is

$$
y_{\min}(x)=\frac{-bx+\sqrt{c-(ac-b^2)x^2}}{c}.
$$

At each valid prediction time, the exterior constraint gives $u\geq(y_{\min}-y-v_yh)/b_h$. Take the largest bound. For a hard record, project the unconstrained command onto that feasible half-line. For a soft record of tier $\rho$, move a fraction $1-1/(5+4\rho)$ of the way to the projected command. Apply the spherical physical floor independently, then clip to the acceleration limit.

A required acceleration can exceed the actuator limit. The simulator still advances with saturated control, so signed clearance may become negative. The local planner has no additional 3D speed-ball constraint. A short horizon, fixed avoidance side, and actuator saturation expose the effects of thrust lag.

| Quantity | Default setting or sampling range |
|---|---|
| Ego speed | 1.1–1.9 m/s |
| Time to closest approach without intervention | 1.45–2.45 s |
| Initial lateral offset | 0–65% of contact distance, with zero offset in the blocked-gate case |
| Observation noise | Per-entity standard deviations of 0.05 m and 0.1 m/s. Differencing independent errors multiplies each standard deviation by $\sqrt{2}$. |
| Thrust lag | Time constant sampled once per encounter from 0.08–0.22 s |
| Background wind | First-order Gauss–Markov process with 0.24 m/s² standard deviation and 0.75 s correlation time |
| Control | 0.05 s period and 4 m/s² acceleration limit |

Buildings, vehicles, and intruders use spherical envelopes. Ground vehicles cross at 0.8–2.0 m/s. Intruders approach at 1.2–2.2 m/s with a bearing offset of up to 45° in either direction. The peer case adds one constant-velocity UAV.

Two classes need special interpretation.

- In a **gate** encounter, the controlled direction becomes longitudinal. A preceding UAV is stationary at the opening. The gate proposal sets waiting distance to that UAV, while the physical aperture stays fixed.
- For a **gust**, the planar test scores clearance from a spherical exposure region. Entry into the gust introduces 2–4 m/s² of lateral disturbance. In a 3D mission, wind regions affect the dynamics, and physical contacts still require an entity or peer.

### Audit one three-dimensional encounter

The following example uses two UAVs in the intruder scenario. It inspects a single trial before searching the magnitude lattice with ten disturbance realizations per candidate.

```python
from cordon.calibration import SceneOracle, save_records
from cordon.language import SurrogateBackend
from cordon.simulation import World

world = World("S3", seed=741, n=2)
initial = world.truth()
reply = SurrogateBackend().propose(world.observe(), None, "deliberative")
proposal = next(
    p for p in reply.proposals
    if initial.entities[p.token.id].kind == "intruder"
)
oracle = SceneOracle(initial, proposal, duration=4.0)
print(oracle.run(magnitude=1.7, seed=61))
row = oracle.record(seed=45001, index=0, rollouts=10)
save_records("runs/scene3d/labels.json", [row])
```

Each `run` call recreates the world, noise stream, mission, and controller history. Use `fixed` to hold other entity records constant, `precedence` to pin gate ordering, `use_filter=True` to apply HOCBF, and `check_reachability=True` to test reachability at each tick. Inspect `TrialReport` for failed plans, failed filters, no-go conditions, collisions, and mission completion.

The 3D gate rim consists of ellipsoidal beads. Changing gate magnitude alone can leave the trajectory unchanged because the aperture is fixed. Vary precedence explicitly to study queue ordering. An isolated UAV with only a wind region has no physical contact pair, so `SceneOracle` rejects that clearance experiment.

For multiple 3D labels, draw independent initial scenes under a consistent class and initialization protocol. Assign a distinct `index` to each scene sharing a class and base seed. Fix the evaluation window in advance because a longer rollout may introduce hazards unrelated to the original proposal.

## Fit one split and evaluate on held-out scenes

This script generates one calibration partition and one held-out partition, each with 200 encounters per class. It enumerates all 21 magnitudes and retains the full search traces. The two independent scene seeds are 30001 and 30002.

```python
from cordon.calibration import (
    evaluate, fit, generate_records, save_factors, save_records, sensitivity,
)
from cordon.core import CLASSES
from cordon.language import SurrogateBackend

backend = SurrogateBackend()

def collect(seed):
    return [
        row
        for kind in CLASSES
        for row in generate_records(backend, kind, 200, seed, rollouts=10, exhaustive=True)
    ]

train = collect(30001)
test = collect(30002)
factors = fit(train, alpha=0.1, epsilon=0.1)
save_records("runs/calibration/fit.json", train)
save_records("runs/calibration/heldout.json", test)
save_factors("runs/calibration/factors.json", factors)
report = evaluate(test, factors, epsilon=0.1)
grid = sensitivity(train, test)
print([r for r in report if r["kind"] == "overall"])
```

The 16-point sensitivity grid reads the original probability vector at each $\epsilon$, recomputes the calibration scores, and selects a fresh order statistic for each $\alpha$. The implementation rejects overlapping calibration and test keys. This grid measures magnitude coverage and scale. Table 14 additionally requires independent flight runs for mission success and path inefficiency.

![Figure 4 redrawn from manuscript aggregates. Class-wise coverage, nominal versus empirical coverage, and raw class factors.](../examples/reported/figures/fig04.png)

*Figure 4 uses manuscript aggregates.* For a local comparison, the [archived exhaustive surrogate split](../examples/results/enumerated/coverage.csv) contains 1,200 held-out encounters. Its pooled coverage is 79.83% for mode decoding, 85.17% for quantile decoding, and 94.75% for conformal decoding. Those values describe one split under this planar protocol. The manuscript reports means and standard deviations over five independent splits.

## Audit the search assumption

With `exhaustive=False`, the Appendix B binary search tests at most five of the 21 candidates per scene. The search reuses the same ten disturbance realizations by default and accepts a magnitude only if the minimum signed clearance is nonnegative. Binary search requires the pass predicate to stay true after its first transition to true. Nested geometric buffers alone cannot establish that property for closed-loop dynamics with lag, saturation, or route switching.

In the archived exhaustive run, **4 of 2,400 encounters** exhibited a pass-to-fail reversal. All four involved waiting at a gate. Binary search missed the smallest passing magnitude in three cases.

| Scene seed | Zero-based scene index | Exhaustive minimum | Binary result |
|---:|---:|---:|---:|
| 30001 | 114 | 1.0 | 1.2 |
| 30001 | 157 | 1.2 | 1.2 |
| 30001 | 164 | 1.0 | 1.2 |
| 30002 | 163 | 1.1 | 1.3 |

The comparison below replays the selection logic over saved candidate minima. Each stored minimum already incorporates the original ten rollouts, so one lookup per queried magnitude suffices.

```python
from pathlib import Path

from cordon.calibration import lattice_search, load_records

root = Path("examples/results/enumerated")
records = load_records(root / "calibration.json") + load_records(root / "heldout.json")

def audit(row):
    if len(row.trials) != 21:
        raise ValueError("all 21 candidates are required")
    by_magnitude = dict(row.trials)
    fast = lattice_search(lambda m, _: by_magnitude[m], seed=0, rollouts=1)
    return row.key, row.monotone, fast.oracle, row.oracle

differences = [audit(row) for row in records if row.monotone is False]
assert len(differences) == 4
assert sum(fast != exact for _, _, fast, exact in differences) == 3
print(differences)
```

For a complete audit, run `exhaustive=True`. A partially evaluated trace can reveal a reversal but cannot certify monotonicity. The `monotone` property returns `None` when the evidence is incomplete and no reversal has been observed. To substitute a reference controller, pass a callable with signature `rollout(magnitude, seed) -> float` to `lattice_search`. It must return finite, signed minimum clearance. Clipping all collisions to zero would classify them as passing.

## Records, metrics, and scope of inference

A [Record](../cordon/calibration/records.py) contains `kind`, `seed`, `index`, `proposal`, `oracle`, `rollouts`, `trials`, and `source`. The first three fields form a unique key. The proposal stores the complete probability vector and the original token, including the entity ID and its six attributes. The trial trace records candidate magnitudes and signed minima in query order. Label and factor files use UTF-8 JSON and encode positive infinity as the string `"inf"`.

| Metric | Definition |
|---|---|
| `coverage` | Fraction of all scenes with a finite target covered by the prediction. Unattainable targets count as uncovered. |
| `extended_coverage` | Extended-real comparison, including $+\infty\leq+\infty$. |
| `mean_magnitude` | Mean prediction before axis clipping or reachability adjustments. |
| `mean_ratio` | Mean prediction-to-target ratio over finite targets. Undefined when no target is finite. |
| `unattainable` | Number of scenes for which the search found no passing candidate. |
| `infinite_predictions` | Number of predictions made infinite by a class factor. |
| `overall` | Statistics pooled over records. Unequal class sizes therefore weight classes by sample count. |

Split conformal reasoning relies on exchangeability within each class under a fixed model, labeling protocol, and error distribution. It concerns marginal magnitude coverage for a new scene in that class. The distinction between finite and extended coverage matters when the oracle is infinite. Axis caps limit even an unbounded prediction in the compiled geometry. Shape choice, time variation, feasibility adjustments, and obstacle motion can all change the eventual trajectory. Interpret the coverage estimate alongside unattainable counts and closed-loop outcomes.

## Reproduce five independent splits

Run the following after an editable installation. Each split has two disjoint partitions of 200 encounters per class. The first pair of seeds is 30001 and 30002. Both seeds advance by two for each new split.

```bash
python scripts/calibration_splits.py --out runs/splits --splits 5 --count 200 --rollouts 10 --seed 30001 --workers 3 --exhaustive --compact
```

Full enumeration evaluates $5\times2\times6\times200\times21\times10=2{,}520{,}000$ local closed-loop trajectories. Omit `--exhaustive` to use binary search. Omit `--compact` to retain labels and trial order. Use a fresh directory when switching to compact mode. For local model weights, provide a model configuration via `--config` and set `--workers 1`. The runner requires a single worker for the Transformers backend.

| Output | What to inspect |
|---|---|
| `split_01/` through `split_05/` | Factors, default coverage, sensitivity, and protocol metadata for each split |
| `splits.csv` | Per-split statistics by class and decoding mode, including seeds and sample sizes |
| `table8.csv` | Coverage, magnitude, prediction-to-target ratio, and raw conformal factors by class |
| `sensitivity.csv` | Across-split statistics at 16 risk-parameter pairs |
| `summary.json` | Seed pairs, computation count, observed reversals, and pooled metrics summarized over splits |

The runner gives each split equal weight. The `_sd` columns use the sample standard deviation with denominator equal to the number of splits minus one. A missing observation in any split leaves the affected aggregate undefined. A single split or an infinite value leaves the affected SD blank. `coverage` is a fraction and `coverage_pct` is a percentage. Only conformal rows carry `q_hat`, whose `overall` entry is the arithmetic mean of the raw class factors. Across-split averages describe the experiment. For inference, use an independently fitted factor file appropriate to the target distribution. The [study pipeline](protocol.md) fixes the first calibration partition for closed-loop runs, avoiding selection by held-out score.

## Regression tests

```bash
python -m pytest -q tests/test_calibration_conformal.py tests/test_calibration_oracle.py tests/test_splits.py
```
