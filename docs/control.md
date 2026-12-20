# Trajectory planning and barrier filtering

[Architecture](architecture.md) · [Geometry](geometry.md) · [Simulation](world.md) · [Experiments](experiments.md)

The controller makes two decisions for each vehicle. First, a receding-horizon planner chooses an acceleration that tracks the current mission target. Then a high-order control barrier function (HOCBF) filter finds the closest command that satisfies the instantaneous physical constraints. The two stages return separate feasibility flags. This distinction matters when a solver returns a braking trajectory or when a valid plan needs a correction before execution.

The implementation follows Appendix A.3, Eqs. (16)–(19). The numerical weights, initialization, transition rules and solver tolerances below specify the reconstruction.

## One control update

```mermaid
flowchart TD
    T["Mission target and observed state"] --> M["Predictive controller"]
    T --> L["Learned policy, when selected"]
    G["Compiled planning constraints"] --> M
    M -->|First command or braking| R["Reference acceleration"]
    L -->|Per-vehicle prediction| R
    F["Current physical obstacles"] --> B["Barrier inequalities"]
    R --> P["Project onto acceleration ball and half-spaces"]
    B --> P
    P -->|Feasible| A["Apply all fleet commands together"]
    P -->|Infeasible| E["Emergency projection and diagnostic"]
    E --> A
```

[The episode loop](../cordon/experiments/episode.py) passes `Compilation.obstacles` to the planner and `Compilation.filter_obstacles` to the filter. Each vehicle keeps its own previous plan. A learned policy can supply the reference command directly. The `no_filter` and `no_floor` ablations bypass the projection while retaining residual diagnostics. See the [ablation definitions](ablations.md) for the exact switches.

The default simulation period is 0.05 s. The planner predicts $H=20$ stages separated by $\Delta=0.1$ s, a 2 s horizon. Only the first acceleration enters the filter. Between planning calls the episode loop reuses that command and applies the filter at each control tick. A change of mission phase also triggers replanning. The planner shifts its previous control sequence by the configured planning interval, interpolates fractional shifts and integrates again from the latest measured state.

| Implementation | Responsibility |
|---|---|
| [config.py](../cordon/control/config.py) | Parameter defaults, domain checks and numerical tolerances |
| [kinematics.py](../cordon/control/kinematics.py) | Prediction, tracking references, unconstrained optimum and recovery bounds |
| [support.py](../cordon/control/support.py) | Predicted obstacle centers, reachability bounds and supporting planes |
| [program.py](../cordon/control/program.py) | Sparse cone program and independent trajectory checks |
| [mpc.py](../cordon/control/mpc.py) | Sequential convex optimization, braking and per-vehicle trajectory history |
| [barrier.py](../cordon/control/barrier.py) | HOCBF inequalities, analytic projection and numerical fallback |
| [conic.py](../cordon/control/conic.py) | Clarabel settings, solver status and finite-value checks |

## Predictive control

### State and obstacle conventions

Within each prediction interval the controller assumes a constant three-dimensional acceleration $u_j$. With observed position $p_0$ and velocity $v_0$, the double integrator gives

$$
p_{j+1}=p_j+\Delta v_j+\tfrac12\Delta^2u_j,\qquad
v_{j+1}=v_j+\Delta u_j.
$$

The [simulator](world.md) also models actuator lag, wind and speed saturation. That difference between the prediction model and the simulated plant motivates replanning from each observation.

For an obstacle with current center $m$ and velocity $\dot m$, the predicted center at look-ahead $t_j=j\Delta$ is $m+t_j\dot m$. The current shape is `Obstacle.q`. For $j=1,\ldots,H$, `future_q[j-1]` supplies the shape at $t_j$. If `future_q` is `None`, the same shape applies throughout the horizon.

The optimization contains $H$ future positions, $H$ future velocities, $H$ acceleration vectors and one scalar slack for each active soft obstacle constraint. Before adding the slacks there are $9H$ scalar variables, $6H$ dynamic equalities, $2H$ altitude inequalities and $2H$ four-dimensional second-order cones. Each cone bounds the Euclidean norm of a velocity or acceleration vector.

### Supporting planes

At a nominal point $\bar p$, solve $Qg=\bar p-m$ and set $n=g/\lVert g\rVert_2$. The supporting half-space at that stage is

$$
n^\top p+\xi \ge n^\top m+\sqrt{n^\top Qn}.
$$

A physical floor or a hard obstacle fixes $\xi=0$. Each soft constraint has its own nonnegative slack. Setting `floor=True` therefore makes a constraint hard even if `hard=False`. If the nominal point coincides with the predicted center, the algorithm first substitutes the direction from that center to the current vehicle position. If necessary, it uses the positive $x$ axis. The resulting candidate still has to pass the feasibility checks.

### Objective and reconstruction parameters

The implementation minimizes the following cost, up to a common positive scaling and a constant independent of the decision variables. Here $r_j$ and $\dot r_j$ are the reference position and velocity, $\mathcal S$ indexes soft constraints and $\rho_\ell$ is the risk tier of constraint $\ell$.

$$
J=\sum_{j=1}^{H}\left[
w_{p,j}\lVert p_j-r_j\rVert^2+
w_v\lVert v_j-\dot r_j\rVert^2+
w_u\lVert u_{j-1}\rVert^2\right]
+\sum_{\ell\in\mathcal S}w_{\rho_\ell}\xi_\ell^2.
$$

Equation (16) leaves the numerical weights unspecified. A small velocity penalty helps the vehicle decelerate near its target. The last prediction stage receives additional position weight. Setting `velocity_cost = 0.0` and `terminal_factor = 1.0` recovers uniform position tracking and effort penalties alongside the slack costs. The sum starts at $j=1$ because the initial state is fixed.

| Parameter | Default | Role |
|---|---:|---|
| `position_cost` | 7.0 | Position tracking per stage |
| `velocity_cost` | 0.15 | Velocity tracking per stage |
| `effort_cost` | 0.18 | Acceleration penalty |
| `terminal_factor` | 3.5 | Multiplier on the final position weight |
| `tier_costs` | 8, 24, 72, 216 | Slack penalties for tiers 0 through 3 |
| `cruise_fraction` | 0.95 | Cruise speed as a fraction of the effective speed cap |
| `braking_fraction` | 0.85 | Fraction of available deceleration used in speed recovery |
| `iterations` | 2 | Maximum convex subproblems per planning call |
| `convex_tolerance` | 0.001 m | Stopping threshold on the largest coordinate change |
| `tolerance` | 0.00002 | Post-solve residual tolerance |
| `max_solver_iterations` | 65 | Clarabel iteration limit for each solve |

The reference accelerates along the target direction at $0.65a_{\max}$ until it reaches cruise speed. Its displacement is capped at the remaining distance. Finite differences of this displacement give the reference velocities.

### Solving and verifying a plan

1. **Compute the free trajectory.** Eliminating the dynamic equalities gives a precomputed linear map from tracking errors to the unconstrained optimum. The controller accepts it directly when acceleration, speed and altitude meet their bounds and the trajectory stays outside every relevant ellipsoid. All soft slacks are then zero. A feasible result with `iterations=0` identifies this path.
2. **Remove unreachable obstacle–stage pairs.** The reachable position lies in the intersection of two balls. One is centered at $p_0$ with radius obtained by trapezoidal integration of the speed bounds. The other is centered at $p_0+t_jv_0$ with radius $a_{\max}t_j^2/2$. The obstacle bounding sphere has radius $\sqrt{\max_i\sum_k |Q_{ik}|}$. Disjointness from either reachable ball removes that pair, with a small numerical allowance.
3. **Initialize the supporting planes.** The controller uses a shifted previous trajectory when available. On the first call, or after substantial penetration of an obstacle by the nominal trajectory, it checks the free path for intersections. A lateral offset near the earliest intersected ellipsoid guides the first set of planes. This leaves the tracking objective unchanged.
4. **Solve and check.** Clarabel handles the sparse equalities, half-spaces, nonnegative slacks and norm bounds. For both `Solved` and `AlmostSolved`, the controller checks that the variables are finite, integrates the returned controls from the observed state, and verifies altitude, velocity, acceleration, slack signs and all assembled supporting planes. A failure can produce `BoundsResidual` or `SupportResidual`.
5. **Refine or brake.** A valid candidate becomes the next nominal trajectory until the change is below tolerance or the iteration budget is exhausted. A failed first obstacle subproblem can be retried around a braking trajectory. If a later refinement fails, the controller keeps its last valid candidate. With no valid candidate it clears the trajectory history and returns a braking reference with `feasible=False`. The filter still processes that reference when enabled.

### Abrupt changes in speed and altitude

A vehicle moving at 2 m/s can slow by at most 0.4 m/s in one 0.1 s prediction interval at $a_{\max}=4$ m/s². A new cap of 0.4 m/s would therefore be infeasible at the first stage. For such changes, the controller applies the temporary upper bound

$$
v_{\mathrm{bound}}(t)=\max\left(v_{\mathrm{cap}},\lVert v_0\rVert-0.85a_{\max}t\right).
$$

For an unreachable increase in minimum altitude, the lower bound follows a climb with acceleration $0.4a_{\max}$ and eventual speed $0.5v_{\mathrm{cap}}$. Platform altitude limits remain active. A requested minimum above the platform ceiling yields `AltitudeConflict`. Neither recovery changes any obstacle geometry.

`PlanResult.feasible` describes the problem with these transition bounds. `strict_feasible` also checks the requested speed and altitude limits at every predicted stage. `speed_recovery` and `altitude_recovery` identify the active transitions. `max_slack` reports the largest relaxation of a soft supporting plane.

## Barrier filter

The filter retains physical obstacles with centers within `filter_range` of the vehicle, excluding the vehicle itself. The default range is 5 m. During a single control update it holds $Q$ fixed and factors it as $Q=LL^\top$. Define

$$
r=p-m,\quad w=v-\dot m,\quad
y=L^{-1}r,\quad \dot y=L^{-1}w,\quad
s=\lVert y\rVert_2,\quad e=y/s.
$$

For a nonsingular separation, the barrier and its derivatives satisfy

$$
\begin{aligned}
h &= s-1, &\dot h &= e^\top\dot y,\\
a &= L^{-\top}e, &
b &= \frac{\lVert\dot y-e(e^\top\dot y)\rVert^2}{s}-a^\top\ddot m,\\
\ddot h &= a^\top u+b.
\end{aligned}
$$

Removing the radial component before squaring the transverse velocity avoids cancellation in the curvature terms of Eq. (18) during nearly radial motion. For obstacle $k$, the residual is

$$
R_k(u)=a_k^\top u+b_k+(\alpha_1+\alpha_2)\dot h_k+
\alpha_1\alpha_2 h_k .
$$

The gains default to $\alpha_1=2$ and $\alpha_2=3$. The filter minimizes the squared distance to the reference acceleration subject to $R_k(u)\geq0$ for every retained obstacle and $\lVert u\rVert_2\leq a_{\max}$.

| Stage | Decision |
|---|---|
| Ball projection | Clip the reference to the acceleration ball. Accept it if every residual passes. With no applicable obstacles the result is `Unconstrained`. |
| Single active plane | Project the reference onto the disk where a violated plane intersects the ball. If the result satisfies every other inequality, it solves the full projection. |
| Multiple active planes | Solve a three-variable convex program, then recompute the original residuals. |
| Emergency projection | If the feasible set is empty or the numerical solution fails verification, maximize the minimum residual with a small effort regularizer. `Minimax` identifies this fallback. If the emergency solve also fails, accelerate along the most violated inequality's normal. |
| Degenerate center | At $s\leq10^{-9}$ the distance derivative is undefined. The filter chooses a deterministic escape direction, reports `DegenerateFloor` and sets `feasible=False`. |

### Reading the diagnostics

| `FilterResult` field | Interpretation |
|---|---|
| `min_h` | Minimum normalized floor clearance. A negative value indicates that the estimated position is inside a floor ellipsoid. |
| `min_psi` | Minimum of $\dot h_k+\alpha_1h_k$, used to check the initial barrier conditions |
| `min_residual` | Smallest $R_k$ after correction |
| `correction` | Euclidean distance between the input and output acceleration vectors |
| `limiting_id` | Obstacle with the smallest residual, or `None` when there are no rows |
| `constraints` | Number of current physical inequalities considered |

With no barrier rows, the three minima are positive infinity in Python. The [archived S6 example](../examples/results/full/summary.json) illustrates how the counters differ. Across 9,944 vehicle updates, 139 commands changed by more than the correction threshold, 37 plans used a transition that failed the strict cap check, and no filtered command failed the residual check.

**Scope of the safety claim.** A feasible filter result certifies the tested algebraic inequalities for one observed state. Proposition 1 additionally requires both initial inequalities and continuous-time feasibility. Sampling, actuator lag, estimation error, changing shape matrices and finite filter range limit what follows from a single successful projection. The [simulator's contact tests](world.md#contact-and-mission-scoring) measure a separate physical outcome.

## Minimal example

```python
import numpy as np
from cordon.control import Controller
from cordon.core import Entity, Obstacle

ego = Entity("U0", "uav", np.array([0., 0., 1.5]), np.zeros(3),
             0.14**2 * np.eye(3), 0.05**2 * np.eye(3))
wall = Obstacle("S1", "building", np.array([2., 0., 1.5]),
                np.zeros(3), np.zeros(3), 0.8**2 * np.eye(3))
pilot = Controller()
plan = pilot.plan(ego, np.array([5., 0., 1.5]), (wall,), 1.8, 0.35)
command = pilot.filter(ego, plan.u, (wall,))
print(plan.status, command.status, command.min_residual)
```

From the repository root, run the [MPC tests](../tests/test_control_mpc.py) and [barrier tests](../tests/test_control_barrier.py).

```bash
python -m pytest -q tests/test_control_mpc.py tests/test_control_barrier.py
```

The tests cover second derivatives by centered differences, analytic projection, opposing half-spaces, singular centers, isolation from semantic constraints, time-varying shapes, state reintegration, recovery bounds and closed-loop obstacle avoidance.
