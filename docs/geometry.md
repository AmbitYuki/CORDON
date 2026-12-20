# From scene estimates to planning constraints

[Architecture](architecture.md) · [Calibration](calibration.md) · [Controller](control.md) · [Ablations](ablations.md)

The [geometry compiler](../cordon/geometry/compiler.py) converts entity estimates and weighted buffer records into obstacle sets for one control tick. The central invariant of the full method is containment. A semantic expansion can request additional clearance, and the feasibility check can withdraw it, while the current physical floor remains available to the controller.

This chapter covers Appendix A.2, steps 3–12 of Algorithm 1 and Eq. (23) in Appendix A.4. Upstream code supplies the decoded or calibrated magnitude and its current weight. The compiler supplies the spatial interpretation.

## Interface and units

```python
from cordon.geometry import Compiler, GeometryConfig

def compile_fleet(scene, policies):
    config = GeometryConfig(horizon=20, step=0.1, class_caps={"ground": 2.5})
    compiler = Compiler(config)
    frame = compiler.prepare(scene)
    return {
        uid: frame.compile(uid, policies[uid].buffers, check=True)
        for uid in scene.goals
    }
```

This example compiles one frame. In an episode, construct a single `Compiler` outside the time loop and call `prepare` once per observation. Each `Prepared` object shares the physical geometry across the fleet. Call `reset()` before reusing a compiler for an independent episode.

| Output | Meaning | Consumer |
|---|---|---|
| `Compilation.obstacles` | Planning obstacles after selection, feasibility checks and pruning | Model predictive controller |
| `Compilation.filter_obstacles` | Current physical floors for every entity except the observing vehicle, including gate beads | Mission guidance, barrier filter and bypass diagnostics |
| `no_go` | The coarse grid remained blocked after withdrawing the soft buffers | Mission guidance requests a hold position. The control loop continues. |
| `reductions` | Number of discrete soft-buffer reductions applied to this compilation | Episode statistics count reductions only on explicitly checked ticks |
| `checked` | Whether the compiler performed a fresh reachability check | Distinguishes a new decision from a reused decision |
| `Obstacle.q` | Current $3\times3$ shape matrix | The filter freezes this matrix within the current control update |
| `Obstacle.future_q` | Array of shape $(H,3,3)$ for the next $H$ stages | Entry zero corresponds to $\Delta$. A value of `None` reuses the current shape. |

Lengths are in metres and times in seconds. The `extent` field stores the squared semiaxis lengths rotated into world coordinates. A shape matrix $Q$ centered at $m$ represents the solid ellipsoid

$$
\mathcal E(m,Q)=\{x:(x-m)^\top Q^{-1}(x-m)\leq 1\}.
$$

A sphere of radius 0.2 m therefore uses `0.2**2 * np.eye(3)`. A gust zone is an avoidance region for the controller. The [world model](world.md#contact-and-mission-scoring) scores gusts through their effect on the dynamics and counts solid contacts separately.

## Physical floor

[`floor_matrix` and `floor_series`](../cordon/geometry/ellipsoids.py) construct an outer ellipsoid at each look-ahead $h$. They apply Eqs. (9)–(10) twice, first to combine the entity extent $E$ and a confidence ellipsoid, then to account for the observing vehicle's radius $r_u$ and tracking margin $\eta$.

$$
\begin{aligned}
\Sigma(h)&=\Sigma_p+h^2\Sigma_v+h\Sigma_a,\\
G(h)&=\mathcal M(E,\chi^2_{3,c}\Sigma(h)),\\
Q_f(h)&=\mathcal M(G(h),(r_u+\eta)^2 I).
\end{aligned}
$$

The trace-minimizing member of the outer-ellipsoid family for the Minkowski sum is

$$
\mathcal M(A,B)=(1+\beta^{-1})A+(1+\beta)B,\qquad
\beta=\sqrt{\frac{\operatorname{tr}(A)}{\operatorname{tr}(B)}}.
$$

The covariance expression follows the text below Eq. (10) on page 13. Here $\Sigma_a$ represents covariance growth per unit time. `confidence` sets the chi-square quantile with three degrees of freedom. The [conformal calibration level](calibration.md) governs the separate prediction of semantic magnitude.

The compiler requires finite, symmetric matrices, a positive definite extent and positive semidefinite covariances up to numerical tolerance. For a known map the covariance may be zero. A positive semidefinite summand of zero trace contributes only the origin, so the implementation returns the other summand directly and avoids division by zero.

**Peer-distance check.** Two spherical aircraft of radius 0.14 m with $\eta=0.045$ m require 0.325 m of center separation at zero uncertainty. With isotropic position standard deviation 0.05 m and confidence 0.95, the current floor radius is approximately $0.325+0.05\sqrt{\chi^2_{3,0.95}}=0.465$ m. The implementation propagates the peer's estimation covariance. It does not add a second independent covariance for the observing vehicle.

## Semantic shape and containment

### Frames and multipliers

The `body` frame orders floor eigenvectors by decreasing eigenvalue and flips the last vector if necessary to obtain a right-handed basis. A sphere uses the identity basis. Repeated eigenvalues of a nonspherical shape can still make the basis sensitive to roundoff, so numerical library versions matter for exact replay.

The `heading` frame aligns its first axis with horizontal velocity and its third axis with the vertical. It falls back to `body` below `heading_threshold`, which defaults to 0.05 m/s.

| Profile | Axis factors $s$ | Effect before clipping |
|---|---|---|
| `iso` | $(1,1,1)$ | Equal scaling |
| `long` | $(1.6,1,1)$ | Longer first axis |
| `wide` | $(1,1.6,1)$ | Longer second axis |
| `flat` | $(1,1,0.6)$ | Shorter third axis |

Let $R$ be the selected orthogonal basis. Write $A=R^\top Q_fR$ and let $D$ be diagonal with $D_{aa}=\sum_b |A_{ab}|$. For class cap $\bar\mu_c$, Eq. (15) becomes

$$
\mu_a=\operatorname{clip}(\lambda_{\mathrm{cal}}s_a,1,\bar\mu_c),\qquad
Q_s=R\operatorname{diag}(\mu_1^2,\mu_2^2,\mu_3^2)D R^\top .
$$

The symmetric matrix $D-A$ is diagonally dominant with nonnegative diagonal, so it is positive semidefinite. Every multiplier is at least one. The absolute row sums are bounded by $\sqrt{3}\lambda_{\max}(Q_f)$, giving the two-sided bound

$$
Q_f\preceq Q_s\preceq\sqrt{3}\,\bar\mu_c^2\,\lambda_{\max}(Q_f)I.
$$

This argument applies independently at every prediction stage. `cap_matrix` returns the spherical upper bound from Lemma 1. The actual expansion uses per-axis clipping, with a default cap of 3.0 and optional `class_caps` overrides.

Positive infinity can arise from insufficient calibration samples and saturates at the cap. Batch compilation skips NaN magnitudes, nonpositive or nonfinite weights, invalid frames or modes, unknown IDs, gate proposals and proposals about the observing vehicle. Duplicate records retain the largest valid weight, clipped to one.

### Worked example and authority decay

![Four stages of the Appendix E example, from the intruder observation and magnitude distribution to the compiled ellipse and its cap](../examples/case/figures/fig10.png)

*Figure 10 reconstruction.* The [Appendix E calculation](../cordon/experiments/audit.py) uses an illustrative magnitude distribution consistent with the example. The 90th percentile is 1.9 and the class factor is 1.19, so $\lambda_{\mathrm{cal}}=2.261$. For `long`, the first multiplier reaches $1.6\times2.261=3.6176$ before clipping. The final vector is $(3,2.261,2.261)$.

Given the remaining authority $\xi$, Eq. (23) interpolates the shape matrices,

$$
Q_{\mathrm{eff}}=Q_f+\xi(Q_s-Q_f),\qquad 0\leq\xi\leq1.
$$

For $Q_s=4Q_f$ and $\xi=0.5$, the semiaxes scale by $\sqrt{2.5}$. The default compiler recomputes geometry at the latest estimated center and velocity, including the current covariance forecast. See [directive lifetimes](cognition.md) for the time dependence of $\xi$.

### What changes in the ablations

| Variant | Geometry used for planning | Physical filter input |
|---|---|---|
| `cordon` | Current floors and any retained semantic expansions | Current floors |
| `no_dominance` | For entities with a valid proposal, scale the diagonal of the rotated raw extent and omit the corresponding floor copy from the planner | Current floors |
| `no_floor` | Same planning rule as `no_dominance` | Current floors retained for diagnostics, projection disabled |
| `no_reanchor` | A [frozen observation](../cordon/geometry/snapshot.py) fixes the additional buffer's center, orientation and shape. The stored velocity selects the heading before prediction velocity is set to zero. | Current floors |
| `no_ladder` | Skip the coarse reachability test and soft-buffer reduction | Current floors |

The containment proof above assumes the full compiler. In the raw-extent variants a `flat` proposal can shrink a semiaxis below the physical floor, and withdrawal of the final soft proposal can leave that entity absent from the planning constraints. [The ablation guide](ablations.md) describes the experimental consequences.

## Gate rims and virtual regions

The aperture $d$ is the clear **diameter** of a gate. Let $r_t$ be the tube radius, 0.065 m by default. The compiler places $B=16$ equally spaced spheres around the centerline circle of radius $R=d/2+r_t$ in the plane orthogonal to the gate normal. The maximum distance from a point on that circle to its nearest sphere center is $2R\sin(\pi/(2B))$. The uninflated sphere radius is therefore

$$
r_{\mathrm{bead}}=r_t+2R\sin\left(\frac{\pi}{2B}\right).
$$

Each sphere then receives its own physical floor. The construction conservatively covers the rim. Too few spheres can close the usable aperture. Labels such as `G1#0` identify individual spheres, while `G1` remains the identifier for queue relations. A semantic request cannot narrow the aperture. Grid connectivity allows detours around a ring, so the simulator checks actual [ordered gate crossings](world.md#gate-crossings) independently.

For experiments with additional exclusion zones, `compiler.prepare(scene, virtuals=forecast_entities)` accepts up to four virtual entities by default. The compiler skips identifier conflicts, gates and UAVs. It labels accepted virtual regions `hard=True, floor=False`. They constrain planning and stay out of the barrier inequalities. Standard experiments add no virtual regions automatically. A caller supplying them is responsible for their spatial scale and lifetime.

## Reachability and the feasibility ladder

The [time-layered voxel graph](../cordon/geometry/occupancy.py) checks for a coarse route to the mission goal. The following spatial resolution, temporal sampling, boundary conditions and search procedure are implementation choices.

1. **Construct the lattice.** Expand the horizontal bounding box of the start and goal by 3 m on each side. Use the platform altitude interval vertically. Space points at most 0.45 m apart by default, insert the start and goal coordinates, and clip out-of-range heights to the vertical boundary.
2. **Rasterize five time slices.** Sample from the current time through the horizon endpoint, round to MPC stages and discard duplicate indices. Extrapolate centers at constant velocity. Evaluate each quadratic form only within its axis-aligned box of half-widths $\sqrt{Q_{ii}}$. A lattice point is occupied only when it lies strictly inside the ellipsoid.
3. **Check connectivity.** Reject an occupied initial source or terminal goal. Freeze the terminal layer and label its six-connected free components. A vehicle that can wait at its source until the last layer and then reach the goal's component has a coarse route. Otherwise propagate reachable cells between layers, permitting waits and up to $\max(1,\lceil v_{\mathrm{grid}}\Delta t/\mathrm{spacing}\rceil)$ dilation steps. Accept arrival at the goal or intersection with its terminal component.
4. **Withdraw soft expansions in order.** Fixed physical obstacles, virtual regions and hard proposals remain in place. Soft records are sorted by increasing tier, with deterministic tie breaks on ID, class, mode, shape, frame, magnitude and snapshot. Each reduction subtracts 0.1 from factors above one, down to one in the full method. The last reduction removes the expansion. This matters because a nondiagonal matrix in the selected frame can give $D$ larger than $A$ even at unit multipliers.
5. **Find the first reachable configuration.** Along this ordered path the blocked set can only shrink. The compiler tests both endpoints and, when necessary, uses binary search to find the first reachable state. If removing every soft expansion still leaves the graph blocked, the result has `no_go=True`.

After the search, pruning compares records for the same entity only when their centers and prediction velocities agree. Containment must hold now and at every forecast stage. A soft constraint cannot replace a hard one or a higher-tier soft constraint. Removing redundant soft constraints preserves the excluded region but can change the accumulated slack penalty.

With `check=False` the compiler reuses the last per-vehicle `no_go` decision and reduction counts for matching record keys. It still updates the current matrices and weights in the default method. Before the first check there are no reductions to reuse. Larger check intervals can delay detection of both a blocked route and a newly open one.

**Interpretation.** The graph can miss collisions between lattice samples and misclassify narrow passages. It omits acceleration limits, coordinated fleet scheduling and motion beyond the frozen terminal layer. The [controller](control.md) performs its own dynamic feasibility checks and instantaneous projection.

## Verification

```bash
python -m pytest -q tests/test_geometry.py
python -m cordon audit --out runs/geometry-example.json
```

The [geometry tests](../tests/test_geometry.py) check outer-ellipsoid support functions, analytic spheres, eigenvalue bounds under random rotations, complete rim coverage, pruning across prediction stages, re-anchoring, preservation of hard constraints and agreement between sparse rasterization and dense quadratic-form evaluation.
