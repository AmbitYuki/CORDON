# Training GCBF+ and MACPO

[Reproduction protocol](protocol.md) · [Simulator](world.md) · [Controller evaluation](experiments.md) · [Training code](../cordon/learned/) · [Tests](../tests/test_learned.py)

The manuscript specifies two learned baselines, randomized training across six scenario families, training budgets and a small hyperparameter search on pages 18–19. This repository implements both algorithms in the shared three-dimensional simulator. It trains from scratch and uses no pretrained controller weights. The network architectures, reward shaping, loss weights, search grid and selection rule below are implementation choices. Identify these controllers as **adaptations** when reporting results.

## Verify the training path

Run from the repository root. The learned controllers require PyTorch and the base simulation dependencies. Language model weights are unnecessary for these commands.

```bash
python -m pip install -e ".[learned,test]"
python -m cordon.learned gcbf_plus --steps 96 --rollout-steps 16 --episode-steps 16 --out runs/controller-check
python -m cordon.learned macpo --steps 96 --rollout-steps 16 --episode-steps 16 --out runs/controller-check
python -m pytest -q tests/test_learned.py
```

Each training command collects 96 joint transitions. The short episodes exercise all six scenario families and check tensor shapes, parameter updates, checkpoint loading and inference. At 16 ticks per flight, many vehicles never reach the first obstacle. These runs provide no basis for ranking the controllers.

### Match the scheduled training budget

The paper pipeline sets the training seed to 131071, searches on separate pilot layouts, and trains the selected configurations for 2 million and 10 million joint environment steps. Run the training stage alone to use those settings and the same experiment directory as the full pipeline.

```bash
python reproduce.py --profile paper --stages train
```

The standalone commands below set the same nominal budgets and training seed. They write to a separate directory, leave the paper runner's metadata untouched, and use the default simulator configuration. The standalone CLI defaults to seed 42 when `--seed` is omitted. Remove `--search` to train with fixed hyperparameters.

```bash
python -m cordon.learned gcbf_plus --steps 2000000 --seed 131071 --search --resume
python -m cordon.learned macpo --steps 10000000 --seed 131071 --search --resume
```

These are target budgets. The additional pilot and validation work is excluded from the two step counts. For an independent search with three validation flights per scenario and candidate, replace `--seed 131071` in both commands with `--seed 42 --validation-cycles 3 --out runs/search-42`. Check the recorded `steps` field before attributing a training budget to a checkpoint. See the [validation record](validation.md) for the scope of executed tests.

Training defaults to CPU. For small matrix operations, benchmark `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` against the system defaults. The paper runner sets PyTorch to one CPU thread during training. The CLI also accepts `--device cuda:0`. Physics integration, sensor simulation and contact detection still run on the CPU. To estimate the local cost of a long run, time 2,048 steps at the default segment length in a separate directory.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--steps` | Required | Cumulative target for joint world transitions. Advancing the entire fleet once counts as one step. |
| `--rollout-steps` | 128 | Maximum transitions collected within one episode before updating |
| `--episode-steps` | 2,400 | Episode time limit, equivalent to 120 s at the default 0.05 s tick |
| `--learning-rate` | 0.0003 | Adam learning rate for the GCBF+ actor and barrier or the MACPO critic |
| `--cost-limit` | 0.025 | MACPO mean per-step cost budget for each role |
| `--kl-limit` | 0.012 | MACPO mean KL divergence limit for each role |
| `--checkpoint-every` | 25 | Updates between checkpoints, with an additional save at normal completion |
| `--pilot-steps` | 8,192 | Training transitions per search candidate |
| `--validation-cycles` | 1 | Held-out evaluation cycles, each containing one flight per scenario family |
| `--out` | `runs/checkpoints` | Directory shared by the two separately named checkpoints |

### Hyperparameter selection

The [search implementation](../cordon/learned/search.py) considers the supplied learning rate and half that rate. MACPO crosses both choices with the supplied cost limit and half the limit, giving four candidates for a positive budget. A zero budget contributes a single choice. The MACPO actor step is controlled by the KL and cost constraints, so the learning-rate sweep changes only its critic.

Candidates share the same pilot seed and held-out layouts. Validation uses deterministic actions, without the external high-order control barrier function (HOCBF) filter. The selection rule first maximizes success rate, then minimizes collision rate, then minimizes mean cost, and finally maximizes mean episodic return. The runner records the scores and per-layout results under `search/<method>/selection.json`. It reinitializes the winning configuration with the final training seed. Pilot training, validation and final training use separate random streams. Main-study results play no role in selection.

## Shared observations and actions

The [rollout loop](../cordon/learned/rollout.py) shuffles S1–S6 once every six episodes. Each training episode uses its scenario's native fleet size. A segment stays within one episode, so every joint action in a batch has the same number of vehicles. The simulator provides independent random streams for layout, wind, state-estimation error and static map noise.

```mermaid
flowchart TD
    S["Noisy scene"] --> R["Mission targets and gate order"]
    S --> G["Local interaction graphs"]
    R --> G
    G --> A["Graph or Gaussian actor"]
    A --> U["Bounded acceleration"]
    U --> W["Dynamics and contacts"]
    W --> S
    G --> H["Barrier and action losses"]
    W --> V["Reward and cost advantages"]
    H --> T["GCBF+ update"]
    V --> M["MACPO update"]
    T --> A
    M --> A
```

[Mission guidance](../cordon/navigation/mission.py) derives the active waypoint from the observed map and gate progress. Its static visibility paths use the physical geometry compiled at episode initialization. The policy receives the current observation and target for each vehicle. It has no access to future trajectories, event labels or evaluation metrics. Ground-truth progress, gate crossings, terminal outcomes and swept clearance enter the training feedback after each action.

### Graph construction

The [encoder](../cordon/learned/graph.py) orders potential neighbors by approximate surface separation. For an ordinary object, it subtracts the object's directional support radius and the ego vehicle radius from the center distance. For a gate, it measures separation from the closest point on the ring's centerline and subtracts the tube and vehicle radii. Gusts perturb the physical dynamics and may influence static route selection. They are excluded from the contact graph.

Each vehicle keeps up to eight neighbors with gaps below 6 m. A mask excludes self-edges and padding. The feature dimensions are fixed across fleet sizes.

| Input | Dimension | Components |
| --- | ---: | --- |
| Node | 8 | Scaled target displacement, clipped target distance, own velocity and altitude |
| Edge | 16 | Relative position and velocity, combined radius, gap, radial speed, predicted closest gap under constant velocity over 2 s, and a six-class one-hot vector |
| MACPO actor input | 40 | Node features concatenated with the nearest edge and the mean of all visible edges |

### Control parameterization

Both policies learn a residual around a waypoint-tracking controller. Let $P_r$ denote projection onto the Euclidean ball of radius $r$, $\Delta p_i$ the target displacement, and $z_i$ a three-dimensional policy output. The shared nominal acceleration and executed command are

$$
\begin{aligned}
u_i^0 &= P_{a_{\max}}\!\left(2.35\left[P_{0.83v_{\max}}(1.2\Delta p_i)-v_i\right]\right),\\
u_i &= P_{a_{\max}}\!\left(u_i^0+0.4a_{\max}\tanh z_i\right).
\end{aligned}
$$

The simulator applies thrust lag, disturbances and velocity limits. Training and candidate validation use the bounded policy command directly. In the main study, [simulate](../cordon/experiments/episode.py) supplies the mission targets and applies the common physical filter when enabled. Report the filter setting with any evaluation of a saved policy. Its presence changes the closed-loop controller being measured.

## GCBF+ graph barrier and actor

The [GCBF+ paper by Zhang et al.](https://arxiv.org/abs/2401.14554) motivates the graph barrier, finite-horizon safety labels, differentiable one-step estimate and safe-action supervision. The [adaptation](../cordon/learned/gcbf.py) uses separate message networks for the barrier and actor. Each processes edge features through two 48-unit SiLU layers, scores messages with attention, applies distance tapering and normalizes over visible neighbors. The actor concatenates the pooled messages with the node features. The barrier reads only the pooled messages and emits one scalar $h_i$ per vehicle. Training adds Gaussian exploration noise with standard deviation 0.12 to the actor residual before the bounded transformation.

### Safety labels

The minimum observed gap for a vehicle is computed over its visible edges.

- **Safe.** The current gap exceeds 0.32 m and all subsequent gaps within the next eight available steps in the same segment exceed 0.08 m. Near the segment boundary, only the recorded suffix is checked.
- **Unsafe.** The current gap is at most 0.08 m.
- **Unlabelled.** Other samples are excluded from the sign-classification terms and can still contribute to the derivative and action losses.
- **Synthetic contact.** For each vehicle with a visible neighbor, move the closest edge radially to 95% of contact distance and assign an unsafe label. These local counterexamples contribute only to the loss. They never alter a simulated trajectory.

The look-ahead labels are computed after collecting a segment. Execution requires a single current observation.

### Barrier residual and action target

For a fixed neighborhood, a differentiable double-integrator model predicts the next graph $G^+$. A vehicle-to-vehicle edge includes both agents' accelerations. Other objects keep their current velocity for one step. The finite-difference residual is

$$
D_i(G,u)=\frac{h_i(G^+)-h_i(G)}{\Delta t}+1.5h_i(G).
$$

A slowly updated barrier network supplies the action target. Linearize its joint residual about $u^0$, set $A=\partial D/\partial u$ at $u^0$ and $b=0.02-D(u^0)+Au^0$, and solve the following soft-constrained projection approximately.

$$
\begin{aligned}
\min_{u,s}\quad &\tfrac12\lVert u-u^0\rVert_2^2+20\lVert s\rVert_2^2\\
\text{subject to}\quad &Au+s\ge b,\qquad s\ge0,\qquad \lVert u_i\rVert_2\le a_{\max}.
\end{aligned}
$$

The implementation uses 16 projected dual-ascent iterations and projects each vehicle's acceleration onto its admissible ball. The resulting joint command $u^*$ supervises the actor. With $[x]_+=\max(0,x)$, the positive loss averages $[0.08-h]_+$ over safe samples. The negative and synthetic contact losses average $[0.08+h]_+$ over their respective masks. The full objective is

$$
\begin{aligned}
L={}&2L_{\mathrm{safe}}+2(L_{\mathrm{unsafe}}+L_{\mathrm{contact}})\\
&+\mathbb E\,[0.02-D]_+
+5\mathbb E\!\left[\left\|(u-u^*)/a_{\max}\right\|_2^2\right].
\end{aligned}
$$

Each segment triggers three joint gradient updates with a gradient-norm cap of 1. After each update, the slow network moves 5% toward the current barrier parameters. The local derivative model omits thrust lag and stochastic wind even though both affect the collected trajectories. Neighbour truncation, soft constraints, finite solver iterations and function approximation limit what the learned barrier can guarantee. Evaluate actual collision rates and clearances in the simulated world.

## MACPO sequential constrained optimization

Section 4.2 of [Multi-Agent Constrained Policy Optimisation by Gu et al.](https://arxiv.org/abs/2110.02793) describes sequential policy updates under local trust-region constraints. The [implementation](../cordon/learned/macpo.py) assigns an independent diagonal Gaussian actor to each training role. The scenario generator supplies at most eight vehicles, indexed in `scene.goals` order. At evaluation sizes above eight, the implementation reuses actors modulo eight. Those evaluations extrapolate beyond the trained team size.

The rollout stores each Gaussian sample before the nonlinear acceleration transformation. Log-probability ratios and KL divergence are computed in that latent space. At inference, actors use their means and require no centralized critic.

### Reward, cost and value estimates

Let $\Delta d_i$ be the reduction in distance to the waypoint held fixed for the current step, and $\Delta g_i$ the number of gates newly passed. Let $S$ and $C$ indicate success and collision. The per-vehicle reward is

$$
r_i=4\Delta d_i+0.75\Delta g_i-0.01\lVert u_i/a_{\max}\rVert_2^2-0.005+3S-2C.
$$

The reward signal is the mean across vehicles. A role incurs unit cost if its observed minimum gap is below 0.25 m, its observed altitude lies outside 0.35–4 m, or the fleet's true swept clearance during the transition falls below 0.08 m. Otherwise the cost is zero. The swept clearance enters only after the action. The budget constrains average per-step cost over the training segment. This quantity has a different denominator from episode collision probability.

The centralized critic concatenates the local embedding and the fleet-average embedding before predicting reward and cost values. Generalized advantage estimation uses $\gamma=0.99$ and $\lambda=0.95$. Success and collision zero the bootstrap value. A time limit or segment boundary retains the next-state estimate. The critic receives five smooth L1 updates per segment.

### Trust-region step

Roles update in a random order within each segment. Each role's reward advantage is weighted by the product of likelihood ratios from roles that have already updated. Let $g$ and $b$ be the reward and cost surrogate gradients, $F$ the Hessian of the mean KL divergence plus $0.05I$, and $c$ the empirical mean cost minus its limit. For one role the local optimization is

$$
\max_d g^\top d
\quad\text{subject to}\quad
c+b^\top d\le0,\qquad \tfrac12d^\top Fd\le\delta.
$$

Automatic differentiation supplies Hessian-vector products. Up to ten conjugate-gradient iterations approximate each of $F^{-1}g$ and $F^{-1}b$. The update takes the natural gradient when feasible, otherwise seeking a point on the intersection of the cost plane and trust ellipsoid. If the trust region cannot reach the cost limit, the solver takes a recovery direction that reduces cost.

Backtracking tries up to ten scales, halving the step each time. A feasible update must respect the measured KL limit and estimated cost budget without decreasing the reward surrogate. If the starting policy exceeds the budget, a recovery step can be accepted when it lowers the cost surrogate and satisfies the KL limit. If every candidate fails, the actor's previous parameters are restored.

## Resume, inspect and evaluate

The standalone CLI writes the following files relative to `--out`. The paper runner places the equivalent files in `runs/<profile>/checkpoints/`.

| File | Recorded state |
| --- | --- |
| `<method>.pt` | Format version, weights, optimizer, random generator states and current-episode action history |
| `<method>.json` | Settings, completed joint steps, updates, episode index and numerical library versions |
| `<method>.jsonl` | Per-segment scenario, layout seed, termination flags, reward, cost and optimization diagnostics |
| `search/<method>/trial_*/` | Each candidate's weights, settings and segment logs |
| `search/<method>/selection.json` | Search seeds, validation layouts, scores and selected configuration |

With `--resume`, increasing the target from 1,024 to 2,048 steps collects 1,024 additional transitions. The loader checks the method, seed, device, simulator and update settings. It reconstructs the unfinished episode by replaying the saved actions from its initial layout, recovering wind, sensor noise and gate reservations. Before the next update, it discards log entries beyond the checkpoint. A fresh training call without `--resume` can overwrite the method's existing checkpoint and log.

For a direct comparison with uninterrupted training, stop on the same segment boundary. Ending a run halfway through a segment causes an extra update on that shorter batch, which changes later training. Bitwise agreement across hardware and library versions is not guaranteed. The loader uses `weights_only=True`. Inference restores the model without replaying the simulator or restoring the optimizer.

```python
from pathlib import Path

import numpy as np

from cordon.learned import load_policy, train
from cordon.simulation import World

path = train("macpo", 256, 42, Path("runs/example"), resume=True)
controller = load_policy("macpo", path)
world = World("S1", 123)
scene = world.observe()
commands = controller.act(scene, scene.goals)
assert all(np.linalg.norm(u) <= world.config.amax + 1e-7 for u in commands.values())
world.step(commands)
```

This one-step example uses the final goals as references. The full experiment supplies stage-specific waypoints. For GCBF+, compare `safe_points`, `unsafe_points` and `boundary_points` against their corresponding losses to check label coverage. For MACPO, `agents` records each role's constraint branch, backtracking scale, surrogate gain, cost change and measured KL divergence. Low acceptance warrants checking the frequency of cost violations, segment length and critic error together.
