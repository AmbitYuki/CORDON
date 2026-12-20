# Archived experiments from version 1.0

[Documentation](README.md) · [Current validation record](validation.md) · [Archived files](../examples/results/) · [Verification results](../examples/results/verification.json)

This archive preserves the original surrogate flights and the exhaustive magnitude search. It answers two practical questions. Can the recorded commands reconstruct the flight? Does a fast search always recover the smallest admissible magnitude? The first check succeeds on all four trajectories. The second reveals a small but measurable failure mode at gates.

All results on this page use the local simulator and the deterministic language surrogate. The manuscript supplies aggregate results but omits its original maps, per-call generations, complete latency samples and trained checkpoints. These observations therefore cannot establish the success rates in manuscript Table 4.

## A numerical check of Appendix E

The [worked example](../examples/results/appendix_e.json) fixes the mode, quantile and class factor shown in the manuscript. The example constructs one compatible discrete distribution because the original figure does not uniquely specify all 21 probabilities.

| Quantity | Computed value |
|---|---:|
| Mode | 1.7 |
| 90th percentile | 1.9 |
| Calibrated magnitude | 1.9 × 1.19 = 2.261 |
| Clipped axis multipliers for `long` | 3.000, 2.261, 2.261 |
| Minimum eigenvalue of compiled matrix minus floor | 1.02046 |
| Minimum eigenvalue of cap minus compiled matrix | 2.20757 |
| Time budget at 1.2 s to contact | 0.820 s |
| Analytic hedge multiplier | 1.75 |
| Hedge speed cap as a fraction of maximum speed | 0.40 |

Both matrix differences have positive minimum eigenvalues in this instance. See the [geometry guide](geometry.md) for the construction and the limits of this check.

## One complete eight-vehicle mission

![Archived flight paths and the minimum fleet clearance over time](../examples/results/full/flight.png)

The [S6 episode](../examples/results/full/summary.json) used seed 7, a 50 ms control interval, a 20-stage prediction horizon with 100 ms spacing and up to two convexification iterations. Eight UAVs completed sixteen gate crossings in 62.15 s. The fleet traveled 262.16 m, 43.81% farther than the sum of direct distances to goal centers. The minimum physical clearance was 0.520 m.

The solver diagnostics add detail beyond the successful outcome. Vehicles spent 112 control ticks in aggregate holding because a route was unavailable. In 37 planning calls the controller needed a transition to the requested limits. The filter corrected 139 commands and reported no infeasible projections.

| Event type | Events | Mean time to protection | Mean time to model directive |
|---|---:|---:|---:|
| Ground vehicle cutting in | 1 | 63.72 ms | 248.03 ms |
| Gate queue | 17 | 422.35 ms | 1,210.50 ms |
| Intruder | 3 | 60.66 ms | 506.07 ms |
| Approaching peer | 88 | 57.91 ms | 513.05 ms |

Nine of 109 event requests missed the deadline or failed acceptance. Mean time to protection was 114.88 ms across all events. A nominal 59 ms analytic service does not always change the active constraints. When the hedge leaves the multiplier at one and the speed cap unchanged, protection starts only when a later directive covers the event. Inspect the [event records](../examples/results/full/event_details.csv) and [breakdown](../examples/results/full/event_summary.csv) to see which directive took effect.

[Independent replay](../examples/results/full/verification.json) regenerated the world from the seed and applied 1,243 recorded action vectors for the fleet. Across 623 saved frames, the maximum position difference was zero. The verifier also checked gate passage, terminal outcome, clearance and length. This tests integration and recording consistency independently of the model.

## Paired pilot across six scenarios

The version 1 [standalone pilot](../configs/studies/pilot.toml) used [quick settings](../configs/quick.toml) and seeds 7, 19 and 34 for each method and scenario. The two methods each completed 18 missions with no collisions. The table reports means over the three seeds. The [episode records](../examples/results/pilot/episodes.csv) and [grouped estimates](../examples/results/pilot/summary.csv) include individual outcomes and sample standard deviations.

| Scenario | CORDON clearance (m) | MPC-CBF clearance (m) | CORDON time (s) | MPC-CBF time (s) |
|---|---:|---:|---:|---:|
| S1 · Static | 0.352 | 0.251 | 19.78 | 13.57 |
| S2 · Traffic | 0.285 | 0.235 | 19.50 | 13.82 |
| S3 · Intruder | 0.363 | 0.339 | 18.45 | 13.25 |
| S4 · Gates | 0.505 | 0.538 | 58.07 | 54.18 |
| S5 · Gust | 0.360 | 0.246 | 39.03 | 13.57 |
| S6 · Mixed | 0.468 | 0.409 | 61.03 | 54.88 |

MPC-CBF reached the goals sooner in all six scenarios. CORDON had greater mean clearance in five, with the exception of Gates. The fixed-margin controller recorded eight infeasible filter calls. CORDON recorded 510 planning fallbacks. They measure failures at different stages. Both methods recorded zero estimated floor-violation episodes in these trials.

The current `--profile pilot` runs a larger experiment. Use the standalone TOML to reconstruct this particular design.

### Why the gust run took longer

A comparison on S5, seed 7, isolates a useful failure trace. During detour tracking, U3 and U1 repeatedly returned `PrimalInfeasible` with the quick configuration. The planner fell back to a braking reference and retained the barrier check.

| Quantity | [Quick](../examples/results/gust_check/quick/summary.json) | [Default](../examples/results/gust_check/default/summary.json) |
|---|---:|---:|
| Arrival (s) | 67.40 | 18.80 |
| Minimum physical clearance (m) | 0.265 | 0.188 |
| Planning calls | 4,045 | 2,256 |
| Calls without a feasible plan | 438 | 0 |
| Infeasible filter calls | 0 | 0 |

Default settings restored progress and reduced the minimum clearance. The comparison changes the horizon, iteration count, planning stride and reachability stride together. It cannot identify a single causal parameter.

## Five independent calibration splits

Each split reserved 200 calibration and 200 held-out examples for each of six entity classes. The five pairs of seeds ranged from 30001/30002 to 30009/30010. An exhaustive sweep scored all 21 magnitudes against the same ten noise realizations per scene. That gives 2,520,000 simplified planar rollouts. We pooled the 1,200 held-out examples within each split, then computed the mean and sample standard deviation across splits.

| Decoder | Coverage | SD in percentage points | Mean predicted / minimum safe magnitude |
|---|---:|---:|---:|
| Mode | 79.18% | 0.97 | 1.077 |
| 90th percentile | 84.77% | 0.55 | 1.167 |
| Class-conditional conformal scaling | 95.03% | 0.44 | 1.278 |

Class-conditional coverage ranged from 89.6% for gates to 99.7% for intruders. The pooled estimate can exceed 90% while a class falls below the target. The figures describe unclipped predictions under this surrogate and labeling protocol. [Class means](../examples/results/splits/table8.csv) · [Split-level records](../examples/results/splits/splits.csv) · [Sixteen risk settings](../examples/results/splits/sensitivity.csv)

![Held-out coverage by class for the first exhaustive split](../examples/results/enumerated/coverage.png)

**Search audit.** The first split contains both [binary search](../examples/results/calibration/report.json) and [exhaustive search](../examples/results/enumerated/report.json) on the same 2,400 examples. Four gate-wait cases violated monotonicity. Binary search missed the smallest safe level in three. The [discrepancy file](../examples/results/oracle_check/deviations.csv) records the sample indices and magnitudes. All five exhaustive splits together contained fifteen observed reversals.

A separate [S3 mission](../examples/results/refit/summary.json) used the first exhaustive fit. Six aircraft arrived in 19.85 s with 0.450 m minimum clearance. In the [3D scene oracle example](../examples/results/scene3d/report.json), two vehicles ran for six seconds with two noisy rollouts per candidate. Every candidate had nonnegative clearance, so the minimum safe level was 1.0. Neither vehicle had to finish the mission for the oracle to accept that level. Progress therefore needs its own metric.

## Timing, disruptions and scaling

- **Runtime ablation.** On [S6, seed 7](../examples/results/runtime/episodes.csv), mean time to first protection rose from 68.54 ms to 564.11 ms when the analytic hedge was removed. This mean includes only protected events. The two policies encounter different events as their trajectories diverge.
- **Disruptions.** The [deadline miss rate](../examples/results/disruptions/episodes.csv) rose from 9.68% in the nominal run to 33.87% with malformed records and 27.05% with a latency fault. The outage run finished in 66.05 s. Text injection had no effect on the deterministic surrogate because it does not interpret natural-language instructions.
- **Fleet size.** The [scale checks](../examples/results/scale_check/episodes.csv) each lasted 80 control ticks for fleets of 4, 8, 12, 16 and 24 vehicles. Every run timed out at the deliberate four-second cutoff. These trials check solver and data paths at each size.

## Recheck or rerun

Use `python scripts/verify_artifacts.py` to verify the archived summaries, labels and actions directly. The following commands run the corresponding designs with the current code in fresh directories. Results can differ between revisions and numerical environments.

```bash
python -m cordon calibrate --out runs/binary
python -m cordon calibrate --exhaustive --out runs/enumerated
python scripts/check_oracle.py runs/binary runs/enumerated runs/oracle_check
python scripts/calibration_splits.py --out runs/splits --splits 5 --count 200 --rollouts 10 --seed 30001 --workers 3 --exhaustive --compact
python -m cordon episode --scenario S6 --seed 7 --out runs/full
python -m cordon episode --scenario S3 --seed 19 --factors runs/enumerated/factors.json --out runs/refit
python -m cordon episode --scenario S5 --seed 7 --config configs/quick.toml --out runs/gust_quick --no-report
python -m cordon episode --scenario S5 --seed 7 --out runs/gust_default --no-report
```

To rerun the four standalone study designs from a POSIX shell, use the following loop.

```bash
for design in pilot runtime disruptions scale_check
do
    python -m cordon study "configs/studies/$design.toml" --config configs/quick.toml --out "runs/archive/$design" --workers 3
done
```
