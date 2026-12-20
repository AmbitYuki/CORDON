# Architecture and manuscript crosswalk

[Project overview](../README.md) · [Parallel cognition](cognition.md) · [Buffer geometry](geometry.md) · [Control](control.md) · [Ablations](ablations.md)

CORDON lets a language model propose how much space a vehicle should leave around a hazard. The simulator estimates the hazard's current position, builds a minimum exclusion region from physical measurements, and computes the acceleration. A reply can arrive several control steps after the observation that prompted it. The distinction between **what the reply describes** and **where the obstacle is now** drives the design.

![Asynchronous Qwen dispatch and analytic hedging feed a directive store. Every 50 ms the compiler rebuilds buffers and the barrier filter reads the physical floor independently.](assets/architecture.svg)

*Default CORDON configuration.* Upper arrows show how proposals enter the directive store. The lower horizontal connection carries current physical constraints directly to the high-order control barrier function (HOCBF) filter. The 20 Hz rate is the simulation clock. Model sizes follow the [Qwen configuration](../configs/qwen.toml).

The references below follow the equations and printed page numbering of the supplied 32-page anonymous manuscript, *CORDON: Language-Authored Semantic Buffers and Parallel Cognition for Safe LLM-Supervised UAV Swarms*. The implementation also needs choices that the manuscript leaves open, especially for navigation, gate reservations, and service-time simulation. Those choices are identified below.

## Follow one control step

Start at [`simulate`](../cordon/experiments/episode.py). Its two loops over vehicles separate reference construction from action selection. Every vehicle sees the same observation time, even when planning takes different amounts of host time.

1. **Observe the fleet once.** [`World.observe`](../cordon/simulation/world.py) returns a noisy `Scene`. The simulator keeps the underlying trajectories, gate crossings, and contact tests separate from the estimates supplied to the policy.
2. **Advance cognition.** [`Runtime.tick`](../cordon/cognition/runtime.py) advances outstanding jobs, updates links, detects incidents, and submits any due periodic request. It installs due hedges and checks incoming replies against the current scene. An accepted buffer retains an entity identifier, shape, magnitude, frame, and lifetime.
3. **Rebuild geometry.** [`Compiler.prepare`](../cordon/geometry/compiler.py) computes common floor matrices. For each observer, `Prepared.compile` excludes the observer itself, applies active weights, and checks reachability when scheduled. This is the second part of Algorithm 1. The first part, validation and magnitude calibration, runs when a reply arrives.
4. **Choose references and actions.** [`Mission.update` and `Mission.guide`](../cordon/navigation/mission.py) assign gate ownership and targets. The default controller solves a receding-horizon problem using the compiled obstacles, speed cap, and altitude floor. [`Controller.filter`](../cordon/control/mpc.py) checks the proposed acceleration against current physical constraints.
5. **Advance all vehicles together.** The experiment calls `World.step` once with the complete action dictionary. [Continuous segment tests](../cordon/simulation/contacts.py) inspect motion over that step. Simulation stops on a fleet success, a collision, or the time limit.
6. **Preserve the replay.** A captured episode stores every applied input in `actions.jsonl`, sampled visualization states in `frames.jsonl`, and the terminal frame even when it falls between samples. [`verify`](../cordon/experiments/replay.py) integrates the saved controls again to check the recorded positions.

The [platform defaults](../cordon/resources/default.toml) use a 50 ms control period and 20 prediction stages at 100 ms each. Planning and feasibility checks have separate strides. A change of mission phase triggers a fresh plan even between scheduled replans. On intervening steps the previous nominal input can be reused while the enabled filter still runs against the latest estimate.

### Which constraints reach each consumer?

| Output | Consumer | Content in a full CORDON run |
| --- | --- | --- |
| [`Effective`](../cordon/core.py) | Compiler, mission, planner | Per-recipient weighted buffer tokens, speed cap, altitude floor, gate precedence, and optional route |
| [`Compilation.obstacles`](../cordon/geometry/compiler.py) | Local model predictive control (MPC) | Physical floors, applicable virtual obstacles, and surviving semantic expansions |
| `Compilation.filter_obstacles` | Static reference search and final barrier evaluation | Current physical obstacles and gate-rim beads, excluding the observer |
| `Compilation.no_go` | Mission guidance | A failed reachability check requests a hold at the current estimate |

Keeping the two obstacle lists separate makes the [floor ablations](ablations.md) interpretable. A planner can use a smaller language-authored ellipsoid while the filter continues to measure the same physical constraint. When the filter is disabled, the bypass still evaluates the barrier for diagnostics.

The comparison methods enter at different points in this loop. [LLM-Waypoints](llm_baselines.md) can replace eligible navigation references and can hold while waiting for a usable instruction. The [learned policies](learned.md) consume the scene and reference targets and directly propose accelerations. The static MPC baseline supplies fixed class multipliers. All methods use the same simulation and mission goals.

## Locate the implementation of a paper result

| Manuscript reference | Entry points | What to inspect |
| --- | --- | --- |
| Sec. 2.1, Appendix A.1, Eq. (7) | [`time_to_contact` and `rank_scene`](../cordon/language/scene.py) | Normalized clearance, symmetric finite differences, minimum contact time across eligible observers |
| Appendix A.2, Eqs. (9–10) | [`floor_series`](../cordon/geometry/ellipsoids.py) | Prediction uncertainty, confidence ellipsoid, two outer approximations, zero-covariance case |
| Eqs. (1), (11) | [`TokenTrie`](../cordon/language/grammar.py), [`constrained_decode`](../cordon/language/decoder.py) | Prefix masks, products of conditional probabilities, summation over admissible token paths |
| Eqs. (2), (12) | [`quantile`](../cordon/language/grammar.py) | Lower inverse CDF on 21 magnitude levels and the tail-mass boundary |
| Eqs. (3), (13–14) | [Magnitude search](../cordon/calibration/search.py), [conformal calibration](../cordon/calibration/conformal.py) | Reused noise draws, unattainable targets, finite-sample rank, and class factors |
| Eqs. (4), (15), Lemma 1 | [`Majorant` and `multipliers`](../cordon/geometry/ellipsoids.py) | Heading and body frames, absolute row sums, axis limits |
| Algorithm 1, steps 8–12 | [`Prepared.compile`](../cordon/geometry/compiler.py), [`VoxelGraph`](../cordon/geometry/occupancy.py) | Gate-rim coverage, hard constraints, and tier-ordered reductions of soft buffers |
| Appendix A.3, Eqs. (8), (16) | [`Controller.plan`](../cordon/control/mpc.py), [`HorizonProgram`](../cordon/control/program.py) | Double-integrator dynamics, supporting planes, conic constraints, slacks, and transient recovery |
| Eqs. (17–19), Proposition 1 | [`barrier_rows` and `filter_action`](../cordon/control/barrier.py) | First and second derivatives, projection of the nominal control, infeasibility diagnostics |
| Appendix A.4, Eqs. (5), (20–21) | [Detector](../cordon/cognition/detector.py), [dispatch](../cordon/cognition/profiles.py), [scheduler](../cordon/cognition/scheduler.py) | Deadline budget, latency quantile, class reliability, preemption, and link loss |
| Eq. (22) | [`hedge_values`](../cordon/cognition/detector.py) | Expansion, speed limit, and evidence-based renewal |
| Eqs. (6), (23–24), Proposition 2 | [`DirectiveSet` and `acyclic_order`](../cordon/cognition/authority.py) | Union, decay, structural guards, route selection, and cycle rejection |
| Algorithm 2 | [`Runtime.tick`](../cordon/cognition/runtime.py), [`simulate`](../cordon/experiments/episode.py) | Event times, message acceptance, per-vehicle readout, and simultaneous state updates |
| Table 3, Appendix B | [Scenarios](../cordon/simulation/scenarios.py), [dynamics](../cordon/simulation/dynamics.py), [contacts](../cordon/simulation/contacts.py) | Random streams, thrust lag, wind, swept contact, and aperture crossing |
| Tables 4–9 and 11–14 | [Study runner](../cordon/experiments/study.py), [statistics](../cordon/experiments/statistics.py), [calibration splits](../cordon/paper/splits.py), [experiment matrix](../cordon/paper/design.py) | Paired trials, seed means, sample standard deviations, bootstrap contrasts, and coverage |
| Appendix E, Figures 10–11 | [`worked_example`](../cordon/experiments/audit.py), [figure construction](../cordon/reporting/figures/examples.py) | Magnitude calibration, saturation, the 0.82 s budget, and endpoint selection under link loss |

## Navigation and shared gate reservations

The manuscript specifies how gate geometry, yielding, and route hints participate in control. The visibility search and reservation rules below are implementation choices. They make wayfinding deterministic across the methods and can materially affect the difficulty of a comparison.

### Static reference search

[`visibility_path`](../cordon/navigation/visibility.py) builds a graph for a route segment using physical obstacles of class `building` and `gust`. The search initially adds 0.15 m to each principal radius. It takes a direct segment when visible. Otherwise it samples 12 horizontal directions around each obstacle and considers upper and lower detours that fit within the altitude bounds.

For a candidate edge from $a$ to $b$, define $d=b-a$. An obstacle has center $m$ and precision $W=Q^{-1}$. The nearest point in the corresponding quadratic metric lies at

$$
t^*=\operatorname{clip}_{[0,1]}
\left(-\frac{(a-m)^\top Wd}{\max(10^{-12},d^\top Wd)}\right).
$$

The search rejects an edge if $(a+t^*d-m)^\top W(a+t^*d-m)\leq 1$ for any obstacle. Dijkstra's algorithm minimizes the sum of segment lengths with vertical displacement scaled by 1.4. If no route exists, it retries with zero added margin, then returns the segment goal for local planning if the retry also fails. The mission caches each path by vehicle and segment. Moving entities, peer predictions, and current semantic expansions remain the local planner's responsibility.

### Gate and goal phases

The mission orders gates by their initial $x$ coordinates. Each gate has at most one owner. An edge `(j, i, g)` means that vehicle `j` should wait for `i` at gate `g`. When the gate is free, the mission chooses an unblocked candidate, breaking ties by numeric vehicle identifier. If every candidate is blocked it falls back to the full candidate set. A late message cannot evict an existing owner.

| Phase | Reference and transition |
| --- | --- |
| `standby` | A non-owner at the first gate holds its initial position. |
| `queue` | A non-owner at a later gate waits at a cached point 3.1 m before the gate. |
| `align` | Approach a point 1.65 m before the gate. Enter transit once lateral error is below the smaller of 0.24 m and 20% of the aperture diameter, and signed distance along the gate normal exceeds −2.75 m. |
| `transit` | Aim 1.55 m beyond the gate. The simulator credits passage only after the true motion segment crosses the aperture. |
| `exit` | Aim 1.75 m beyond the gate until the measured forward distance reaches 1.22 m or the exit timer reaches 3 s. |
| `hint` | After all required gates, follow a valid absolute route and advance past waypoints within 0.5 m. |
| `approach` and `land` | Track intermediate visibility points and then the goal. Success requires all gate passes and all vehicles within the goal tolerance, 0.45 m by default, without collision. |
| `no_go` | Use the current position as the reference when the reachability check fails. The enabled filter still evaluates the action. |

**Ownership release and exit guidance have different thresholds.** Once passage is recorded, the gate can admit another vehicle after the owner moves more than 0.85 m ahead of the gate or more than 2 s elapse. The departing vehicle may still be following its exit target. Serial passage can dominate completion time for large fleets. A surrogate that proposes the same order as the deterministic tie-breaker may have little effect on the outcome.

## Reproduction assumptions and checks

- The [default settings](../cordon/resources/default.toml) and [service profiles](../cordon/cognition/profiles.py) encode the platform limits, planning horizon, barrier gains, trigger threshold, and nominal endpoint data. The default position confidence is 0.95. Observation variances use squared noise scales. The 0.045 m tracking margin is a configurable allowance without a proof that it bounds every simulated disturbance.
- `Compiler.prepare(scene, virtuals=...)` accepts additional virtual entities. The default model interface does not generate them. Gate beads represent the rim, and language proposals cannot enlarge those beads into the opening.
- The reservation manager has a fleet-wide view. A study of decentralized negotiation would need a separate per-vehicle ownership protocol.
- The scheduler models concurrent service on a virtual clock. The host executes inference calls sequentially. Distributed transport, GPU continuous batching, and speculative decoding kernels are outside this simulator.
- The manuscript's continuous-time claims depend on feasibility and model assumptions. The implementation updates predicted geometry between ticks and freezes shape during a barrier evaluation. Discrete execution, thrust lag, and estimation error motivate separate checks for collisions, floor incursions, and infeasible filters.

Run the Appendix E arithmetic and inspect a fresh scene from the repository root.

```bash
python -m cordon audit
python -m cordon inspect --scenario S6 --seed 7 --out runs/inspection.json
```

The audit uses an illustrative magnitude distribution and extent. It should return $1.9\times1.19=2.261$ before axial clipping, a long-axis multiplier of 3, and a deadline budget of 0.82 s. The scene inspection uses the configured backend and records its actual proposals. See [validation](validation.md) for numerical checks and [experiments](experiments.md) for batch execution.
