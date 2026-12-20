# Closed-loop simulation and physical clearance

[Architecture](architecture.md) · [Geometry](geometry.md) · [Controller](control.md) · [Experiments](experiments.md)

The [simulator](../cordon/simulation/) maintains a physical state and a separate observation for each tick. Controllers receive noisy estimates. Mission scoring uses the simulated trajectories, including contacts between consecutive samples. This separation lets an experiment distinguish an estimated barrier violation from physical contact.

The environment follows Appendices A.1 and B and the scenario counts in Table 3. Lengths are in metres, time in seconds, velocity in m/s and acceleration in m/s².

![Eight simulated vehicles flying through two gates in S6, with the minimum physical clearance over time](../examples/results/full/flight.png)

*Archived S6 episode, seed 7.* The upper panel shows a horizontal projection of the flight paths. The lower panel reports the smallest three-dimensional clearance over each integration interval. In this [surrogate-backend run](../examples/results/full/summary.json), the fleet recorded 16 gate passes and a minimum clearance of 0.520 m. A crossing of traces in the projection alone does not establish a collision.

## Scenario protocol

| ID | Scenario | UAVs | Buildings | Ground vehicles | Intruders | Gates | Gust zones |
|---|---|---:|---:|---:|---:|---:|---:|
| S1 | Static | 5 | 2–4 | 0 | 0 | 0 | 0 |
| S2 | Traffic | 6 | 1–2 | 1–3 | 0 | 0 | 0 |
| S3 | Intruder | 6 | 1–2 | 0 | 1 | 0 | 0 |
| S4 | Gates | 8 | 1–2 | 0 | 0 | 2 | 0 |
| S5 | Gust | 6 | 1–2 | 0 | 0 | 0 | 1–2 |
| S6 | Mixed | 8 | 3 | 1 | 1 | 2 | 1 |

The paper specifies the entity counts, start-to-goal distance, line formation, dynamic-object speeds, gate apertures and gust intensity. The precise placements, distributions and temporal correlations below describe the [reconstructed generator](../cordon/simulation/scenarios.py). Continuous draws are uniform over the indicated intervals unless otherwise specified. Integer ranges include both endpoints. The optional `n` argument overrides the default fleet size.

### Formation and mission

The fleet starts along the $y$ axis at height 1.5 m, centered at $(0,0,1.5)$. For $n$ vehicles, spacing $s=1.4$ m and index $i=0,\ldots,n-1$, the initial and goal positions are

$$
p_i(0)=\left(0,\left(i-\frac{n-1}{2}\right)s,1.5\right),\qquad
g_i=p_i(0)+\left(\sqrt{L^2-\delta^2},\delta,0\right).
$$

A single mission length $L\in[18,24]$ and lateral offset $\delta\in[-0.45,0.45]$ apply to the entire formation. Each vehicle has a straight-line goal distance of exactly $L$.

### Entity generation

| Entity | Placement and motion |
|---|---|
| UAVs `U0`, `U1`, … | Spherical bodies with default radius 0.14 m and zero initial velocity. Goals preserve the initial formation. |
| Buildings `S1`, `S2`, … | Ellipsoids with semiaxes sampled from 0.6–1.05, 0.5–1.0 and 1.0–1.6 m. The center height equals the vertical semiaxis. Yaw is uniform over a full turn. |
| Ground vehicles `T1`, `T2`, … | Cross the corridor from either side at 0.8–2.0 m/s. At longitudinal position $x$, centerline crossing occurs at $x/1.65$ plus an offset from −1.5 to 2.5 s. A vehicle turns by 22.5° after traveling 2 m beyond the formation's outer edge. |
| Intruder `D1` | Flies at 1.2–2.2 m/s along a straight line within 45° of the negative $x$ direction. The generator computes the initial position from a nominal intercept and arrival time before the controller takes any action. |
| Gates `G1`, `G2` | Centers at $x=0.34L$ and $0.68L$, with lateral offsets in ±0.25 m and height 1.5 m. Normals deviate by up to 8° from the positive $x$ direction. Clear diameter ranges from 1.6 to 2.2 m. Tube radius is 0.065 m. |
| Gust zones `W1`, `W2`, … | Fixed ellipsoids apply a lateral acceleration of 2–4 m/s² in either direction. Membership uses the true position at the start of the step. Accelerations add where zones overlap. |

The generator rejects candidate buildings whose horizontal centers are within 2.6 m of a previous building or gust center, or within 1.45 m of a dynamic object's initial straight track. It allows 256 attempts per building. In gated scenes, buildings and gust centers lie at least 3.35 m and 3.25 m, respectively, from the corridor centerline. This leaves room for gate alignment and affects the frequency of gust encounters in S6. S5 and controlled custom encounters provide complementary evidence about the gust response.

## What advances on a tick

```mermaid
flowchart TD
    S["Physical state at tick k"] --> O["Cached observation with estimation error"]
    O --> D["All vehicles compute commands from this snapshot"]
    S --> G["Wind sample and true gust membership"]
    D --> I["Integrate all UAVs together"]
    G --> I
    S --> T["Evaluate traffic tracks at the next time"]
    I --> C["Check swept segments and ordered gate crossings"]
    T --> C
    C --> M["Update clearance, path length and mission outcome"]
    M --> N["Advance sensor errors and invalidate the observation"]
    N --> O
```

[`World.step`](../cordon/simulation/world.py) accepts exactly one finite three-vector per UAV. All commands apply to the same interval. `World.observe()` caches the current sensor snapshot, so repeated reads within a tick cannot resample noise. `World.truth()` exposes the physical state to evaluation code. Treat arrays in both snapshots as read-only.

### Actuator dynamics and saturation

The [integrator](../cordon/simulation/dynamics.py) clips the command to the Euclidean ball of radius `amax`. Denote the resulting zero-order hold by $u$, the initial actuator acceleration by $a$, the first-order thrust time constant by $\tau$, the integration interval by $h$ and the fixed disturbance during the interval by $d$. With $J=\tau(1-e^{-h/\tau})$, the unsaturated update is

$$
\begin{aligned}
a^+ &= u+(a-u)e^{-h/\tau},\\
v^+ &= v+(u+d)h+(a-u)J,\\
p^+ &= p+vh+\tfrac12(u+d)h^2+(a-u)\tau(h-J).
\end{aligned}
$$

The [default platform](../cordon/simulation/config.py) uses $h=0.05$ s, $\tau=0.12$ s, a 2 m/s speed limit, a 4 m/s² command limit and a 0.14 m body radius. Setting `thrust_lag=0` gives the ideal double integrator. If the predicted speed exceeds the limit, the integrator projects the velocity onto the speed ball and approximates displacement by $\tfrac12 h(v+v^+)$ using the clipped final velocity. This substitution makes saturated motion approximate.

### Background wind and localized gusts

The wind model evolves one shared process and one independent process per vehicle. Each process follows

$$
w_{k+1}=\rho w_k+\sigma_w\sqrt{1-\rho^2}\,z_k,\qquad
\rho=e^{-h/\tau_w},\qquad z_k\sim\mathcal N(0,I).
$$

With default parameters, $\sigma_w=0.08$ m/s² and $\tau_w=0.65$ s. The common component contributes 60% of the variance before clipping. Vehicle $i$ receives $\sqrt{0.6}\,w_{\mathrm{common}}+\sqrt{0.4}\,w_i$. The simulator limits this background vector to 0.4 m/s², then adds the acceleration of every occupied gust zone. `WorldConfig` exposes the variance fraction, amplitude, time constant and norm limit.

## Observation model and paired trials

Static map offsets are sampled once per episode. Moving entities have temporally correlated, zero-mean Gaussian position and velocity errors with marginal standard deviations of 0.05 m and 0.1 m/s. Correlation limits the rapid fluctuations that would arise from differencing independent position samples.

For one axis, define the standardized error $s=(e_p/\sigma_p,e_v/\sigma_v)^\top$ and $x=h\sigma_v/\sigma_p$. When both scales are positive, the transition is

$$
F=e^{-x}
\begin{bmatrix}
1+x & x\\
-x & 1-x
\end{bmatrix},\qquad
s^+=Fs+\nu,\qquad
\nu\sim\mathcal N(0,I-FF^\top).
$$

Starting with identity covariance preserves each standardized marginal across updates. If either scale is zero, the implementation evolves independent first-order processes with a 0.4 s time constant and scales the zero-error channel to zero. The observed acceleration of a moving object is set to zero for constant-velocity prediction. The default `acceleration_noise` of 0.02 contributes $0.02^2 I$ to the covariance growth term in the [physical floor](geometry.md#physical-floor).

A NumPy `SeedSequence` spawns four independent streams, in order, for scene layout, background wind, moving-object estimation errors and static map offsets. With identical configuration, fleet size, step size and seed, policies share the same random inputs. Sensor error advances once per step, even when a policy skips an observation. Trajectories can still diverge and enter different gust zones. The [experiment protocol](experiments.md) describes how paired seeds are aggregated.

## Contact and mission scoring

The [contact evaluator](../cordon/simulation/contacts.py) checks the initial state and the entire segment between each pair of successive positions. A straight-line crossing between samples is therefore detectable. The chord approximates curved motion under acceleration and a turn that occurs inside a control interval.

### Physical separation

| Pair | Clearance calculation |
|---|---|
| UAV and peer | Project the origin onto the relative-position segment, clamp the segment parameter to $[0,1]$, and subtract both vehicle radii from the closest distance. |
| UAV and building, ground vehicle or intruder | Use bounding spheres to reject pairs that cannot lower the current minimum. Transform the relative segment to the solid ellipsoid's principal frame, compute the Euclidean segment-to-solid distance, then subtract the aircraft radius. |
| UAV and gate rim | Evaluate the distance to the circular rim at both endpoints and at candidate interior extrema. The continuous ring is independent of the [planner's bead approximation](geometry.md#gate-rims-and-virtual-regions). |
| UAV and gust zone | Membership changes the disturbance. Gust zones contribute no solid-contact term. |

For an external point, `segment_ellipsoid_distance` obtains the surface projection through a Lagrange multiplier and a one-dimensional root search. A segment entering the solid has zero distance to it before subtracting the UAV radius. The environment has no separate terrain or ground-contact model. The planner enforces the flight altitude interval.

For a gate, let $d$ be the signed distance to its plane, $r$ the radial distance in that plane, $b$ the tube radius, $R=\mathrm{aperture}/2+b$ the centerline radius and $r_u$ the UAV radius. The signed rim clearance at that position is

$$
c_{\mathrm{rim}}=\sqrt{d^2+(r-R)^2}-b-r_u.
$$

The evaluator tests possible interior stationary points against this original distance expression. This retains the three-dimensional clearance even for oblique gate approaches.

### Gate crossings

A valid crossing moves from negative to nonnegative signed plane distance. At the interpolated crossing point, the radial distance plus the body radius must be strictly smaller than the clear aperture radius. Each vehicle must pass gates in increasing order of their true $x$ coordinates. Flying around a gate earns no pass. Crossings within one step are processed in order of their fractional crossing times.

`gate_conflicts` counts the start of each consecutive interval in which at least two vehicles occupy the same gate opening at a sampled endpoint. The occupancy test requires the center to lie within the aperture radius and within $b+r_u$ of the gate plane. This diagnostic is recorded separately from solid contact.

### Episode outcomes

- **Success** requires all vehicles to be within 0.45 m of their respective goals at the same time, every required gate to have been passed in order, and no previous contact.
- **Collision** occurs when signed clearance is at most $10^{-10}$ m. The collision flag remains set for the rest of the episode.
- **Timeout** is imposed by the [episode runner](../cordon/experiments/episode.py), with a default horizon of 120 s.
- **Clearance** is the smallest separation in the most recent interval in `clearance` and the smallest over the full trajectory in `min_clearance`. Both report zero at contact. `min_signed_clearance` preserves the contact sign, but its negative magnitude is unsuitable as a penetration-depth estimate. A single vehicle in empty space has infinite minimum clearance.

## Run an isolated simulation

The following example advances a seeded world for 50 ticks with zero requested acceleration. Wind can still move the fleet.

```python
import numpy as np

from cordon.simulation import World, WorldConfig

world = World("S6", seed=11, config=WorldConfig())
for _ in range(50):
    observation = world.observe()
    actions = {uid: np.zeros(3) for uid in observation.goals}
    world.step(actions)
    if world.success or world.collision:
        break
print(world.time, world.min_clearance, world.passed)
```

For a custom initial state use `World.from_scene(scene, seed=11, config=WorldConfig())`. Supply one goal for each `uav` and a symmetric positive definite `extent` for each entity. Gate normals must have unit length and apertures must be positive. Ground vehicles and intruders in a custom scene retain their supplied initial velocities. Use a consistent UAV radius in `WorldConfig`, the vehicle shape matrices and the geometry compiler.

Initial scene events appear only on the first frame. The world rebuilds `inside` and `passes-through` relations on every snapshot. Zone membership follows the positions in that snapshot, while pending gates reflect completed physical crossings.

Run the [world tests](../tests/test_world.py) from the repository root to check scenario bounds, random streams, actuator response, speed saturation, gate order, ellipsoid distances and contacts between frames.

```bash
python -m pytest -q tests/test_world.py
```
