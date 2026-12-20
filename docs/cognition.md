# Parallel cognition, deadlines, and directive merging

[Architecture](architecture.md) · [Qwen inference](qwen.md) · [Language interface](language.md) · [Ablations](ablations.md)

The CORDON runtime maps a timestamped scene to a set of active constraints for each vehicle. It can schedule an immediate analytic response and a slower model request for the same hazard. The controller uses the constraints available at each tick to compute acceleration. This page covers Appendix A.4, Algorithm 2, Tables 2 and 9–11, and Figure 11.

## A closing event in four timestamps

Imagine that U0 is approaching intruder D2 with 1.2 s to contact. The dispatcher reserves 0.38 s for application and a protective margin, leaving 0.82 s for a model response. The analytic hedge can act while a remote reflex model decodes. A periodic global reply may arrive later and still contribute a valid route or speed limit.

![Appendix E timing example with a hedge at about 60 ms, a remote reply at 421 ms, an 820 ms deadline, and a global reply at 1710 ms.](../examples/reported/figures/fig11.png)

*Figure 11, reconstructed from the manuscript's worked example.* The 421 ms remote reply illustrates one event. With jitter disabled, the simulator uses the Table 10 median of 332 ms. The figure rounds the hedge delay to 60 ms. The default median is 59 ms. [View the vector figure](../examples/reported/figures/fig11.pdf).

| Time | Meaning | Consequence |
| --- | --- | --- |
| Observation | The originating scene was captured. | Entity identifiers, relations, and route drift refer to this snapshot. |
| Deadline | The event time plus the remaining response budget. | It determines endpoint eligibility and whether a completed request counts as a miss. |
| Issue | A hedge becomes available or simulated model service finishes. | The directive's time to live (TTL) starts here. |
| Readout | The first control tick that observes completion. | The runtime tests the record against the latest scene before applying it. |

A response issued at 59 ms may first influence a 50 ms control loop at 100 ms. The log preserves both times. Simulated service uses seconds. Fields ending in `_ms` use milliseconds.

## Runtime boundaries

| Module | Responsibility | Checkable behavior |
| --- | --- | --- |
| [`profiles.py`](../cordon/cognition/profiles.py) | Latency estimates, reliability scores, endpoint choice | A tighter deadline can eliminate a slower endpoint. |
| [`scheduler.py`](../cordon/cognition/scheduler.py) | Earliest-deadline-first (EDF) queue and preemptible service slots | A resumed job consumes only its remaining service time. |
| [`detector.py`](../cordon/cognition/detector.py) | Closing pairs, gates, gusts, link loss, and external alerts | A persistent incident issues one event request and may renew its hedge. |
| [`inference.py`](../cordon/cognition/inference.py) | Backend invocation, fault perturbation, and telemetry | Attempt counts and measured inference time remain separate from simulated service time. |
| [`authority.py`](../cordon/cognition/authority.py) | Structural checks, drift guards, expiry, and per-recipient merging | At a fixed time and scene, duplicate records and insertion order leave the default join unchanged. |
| [`faults.py`](../cordon/cognition/faults.py) | Link schedules and response perturbations | Independent streams modify message delivery or content without directly changing vehicle state. |
| [`runtime.py`](../cordon/cognition/runtime.py) | Event processing and instrumentation | Event and job identifiers connect detection, submission, acceptance, and protection. |

[`Runtime.tick`](../cordon/cognition/runtime.py) first advances service to the scene time, refilling slots at their exact virtual completion times. It then updates links, detects incidents, dispatches event jobs, and submits a periodic request if due. Finally it installs due hedges, processes completed replies, expires invalid records, and returns one `Effective` view per vehicle. A second call at the same timestamp reads existing state without resubmitting work. Nonfinite, negative, or decreasing times raise an error.

Each job retains its original scene. When service completes, the host invokes the backend on that snapshot and checks the result against the current scene. Several virtual jobs can overlap while the host executes inference calls sequentially. Use `inference_ms` for measured backend latency and `latency` for simulated time since dispatch. The simulation makes no real-time throughput guarantee.

## Detecting hazards and assigning deadlines

For an ordinary object, let $r=p_{\mathrm{obj}}-p_{\mathrm{ego}}$ and $w=v_{\mathrm{ego}}-v_{\mathrm{obj}}$. The detector requires $r^\top w>0$ and a [time to contact](../cordon/language/scene.py) below the default 3 s threshold. It adds two engineering checks for peer UAVs to suppress velocity noise. Relative speed must reach 0.25 m/s, and the constant-velocity closest approach must be within 1.15 m. These thresholds affect dispatch only. They never shrink a physical floor.

| Event | Trigger or selection rule |
| --- | --- |
| Gate queue | A pending `passes-through` relation, a gate ahead by less than 5 m, lateral distance at most 1.5 m, and axial speed above 0.15 m/s |
| Gust | An approaching region can trigger a closing event. An `inside` relation triggers an entry event with zero contact time. |
| External alert | A distinct, known subject and object, finite contact time, and either high severity or contact time below the trigger threshold |
| New link loss | Select the most urgent detected pair for the vehicle. If none exists, use the nearest other entity. Cap the contact time at 1.68 s. |

The detector groups events by subject, object, and event kind. It retains an unseen incident for a 0.35 s grace interval before releasing it. A momentary loss of evidence therefore does not continually enqueue new jobs.

For a pair with contact time $\tau$ at event time $t_e$, the remaining budget and absolute deadline are

$$
\Delta_{\mathrm{dead}}=\tau-T_{\mathrm{app}}-T_{\mathrm{guard}},
\qquad d=t_e+\Delta_{\mathrm{dead}}.
$$

The manuscript gives the combined 0.38 s allowance in the Figure 11 example. This implementation assigns 0.08 s to application and 0.30 s to the guard. For link loss, the Table 11 budget of 1.30 s implies a 1.68 s contact-time cap after restoring that allowance. A more urgent pair keeps its shorter time. The runtime records negative budgets and the default dispatcher declines jobs that cannot finish in time.

## Routing and service slots

The [Table 10 profiles](../examples/reported/tables/table10.md) give reference lengths and delays. The five reliability values below correspond, in order, to buildings, ground traffic, intruders, gates, and gusts. Peers use the intruder score because the table omits a separate peer class. The scores rank eligible endpoints. The simulator never draws a success or failure from them.

| Endpoint | Input / output tokens | Median / P95 in ms | Tokens/s | Reliability by class |
| --- | ---: | ---: | ---: | --- |
| `deliberative` | 1,152 / 96 | 1,710 / 2,380 | 71 | 0.97, 0.94, 0.88, 0.93, 0.91 |
| `remote` | 214 / 26 | 332 / 521 | 118 | 0.94, 0.90, 0.84, 0.82, 0.88 |
| `onboard` | 214 / 26 | 411 / 563 | 86 | 0.86, 0.79, 0.71, 0.64, 0.76 |

The manuscript does not supply raw latency samples or a fitted length model. The implementation matches each reference median and splits the estimated overhead equally between a fixed term and an input-length term. Let $r$ denote decode rate, $L_{\mathrm{in},0}$ and $L_{\mathrm{out},0}$ the reference lengths, and $W$ the predicted queue wait. Convert the table's times to seconds before applying

$$
\begin{aligned}
R &= T_{50}-L_{\mathrm{out},0}/r,\\
\widehat S &= \tfrac{R}{2}\left(1+L_{\mathrm{in}}/L_{\mathrm{in},0}\right)+L_{\mathrm{out}}/r,\\
\sigma &= (T_{95}-T_{50})/\Phi^{-1}(0.95),\\
B_\beta &= W+\widehat S+\Phi^{-1}(\beta)\sigma .
\end{aligned}
$$

The default $\beta=0.95$ admits an endpoint when $B_\beta\leq\Delta_{\mathrm{dead}}$. Among connected, enabled candidates, the dispatcher chooses the highest reliability, breaking ties by the smaller bound and then by endpoint name. A sufficiently loose event deadline can admit the global model. The independent periodic global job runs every 2 s for online recipients.

Default estimates use the reference lengths. The [whole-scene ablation](ablations.md) scales the global estimate with the number of visible records. The optional `lengths` argument to `dispatch` accepts endpoint-specific length pairs. Actual token counts become available only after generation and cannot affect a routing decision already made.

The scheduler samples service time from the Gaussian approximation with a 10 ms minimum. Setting `jitter=false` fixes it at the estimated median. Queue estimates use expected remaining service and preceding EDF jobs. The dispatcher has no access to the actual sampled finish times.

- Four slots are available by default. Waiting jobs sort by absolute deadline, then event before periodic request, then job number.
- When all slots are occupied, a reflex endpoint may preempt the deliberative job with the latest scheduling key. The scheduler preserves completed work and places the remainder back in the queue.
- A freed slot takes its next job immediately in virtual time. Completion can fall between control ticks.
- Link loss excludes both remote endpoints. A returning remote result is delivered only to recipients still online at readout. Existing valid directives continue to age. Onboard service, the analytic hedge, and the physical floor can remain available.

## Hedge and model actions

The analytic hedge uses a separate delay stream and consumes no model slot. In Eq. (22), $\tau_h$ is the reference contact time, $\kappa_h$ the gain, $\bar\mu$ the expansion cap, and $v_{\mathrm{lo}}$ the minimum hedge speed cap.

$$
\begin{aligned}
\mu^h &= \min\left(\bar\mu,1+\kappa_h\max(0,\tau_h/\max(10^{-8},\tau)-1)\right),\\
v^{\max,h} &= \max\left(v_{\mathrm{lo}},\bar v\min(1,\tau/\tau_h)\right).
\end{aligned}
$$

Defaults are $\tau_h=3$ s, $\kappa_h=0.5$, $\bar\mu=3$, $\bar v=2$ m/s, and $v_{\mathrm{lo}}=0.45$ m/s. The delay profile has a 59 ms median and 71 ms P95. For ordinary objects the hedge supplies a tier-3 soft isotropic buffer and a speed cap. Gate hedges supply a speed cap only, keeping the opening clear.

The default hedge lasts 1.5 s. Continued closing evidence below the trigger allows renewal every half lifetime. Losing evidence stops renewal and leaves the last directive to expire normally. Gate queues, gust entry, and link loss are one-shot events.

| Reflex action | Interpretation in [`_act`](../cordon/cognition/authority.py) |
| --- | --- |
| `HOLD` | Limit the requested speed to at most the configured hedge speed floor. The plant still has finite acceleration. |
| `YIELD` | For a gate event, add a wait edge to the nearest earlier vehicle by identifier among pending participants. |
| `CLIMB` | Request an altitude floor 0.45 m above the observed height, capped by the platform ceiling. A higher existing request can prevail. |
| `SPREAD` | Keep the proposed target buffer. If absent, supply an isotropic fallback with magnitude 1.2. |
| `SIDESTEP` | Keep the proposed shape. If the target record is missing, supply a wide fallback with magnitude 1.3. |

Each valid non-gate buffer has its own TTL and goes through magnitude calibration. Other fields use the longest proposal TTL in the reply, or 1 s when there are no records. A valid late reply can enter the store even though the request counts as a deadline miss. The [unconstrained decoder](../cordon/language/transformers_backend.py) can make one corrective attempt. The scheduler charges an additional service interval under the original deadline before releasing that result.

## Merge semantics and stale observations

[`DirectiveSet.join`](../cordon/cognition/authority.py) takes the union of immutable records. Readout applies the following rules independently for each recipient.

| Component | Merge rule | After expiry |
| --- | --- | --- |
| Buffer | Union of distinct tokens and maximum authority for repeated identical records | Interpolate the matrix toward the current floor in the default compiler |
| Speed cap | Minimum of the active, weighted caps | Relax toward the platform maximum |
| Altitude floor | Maximum of the active, weighted floors | Relax toward the platform minimum |
| Gate precedence | Union of edges by gate, with cycle rejection | Remove expired edges |
| Route hint | Largest lexicographic key by source priority, issue time, and identifier, with the route as a final tie-breaker | Withdraw the hint |

Continuous fields have unit authority until $t_d+T$ for issue time $t_d$ and TTL $T$. Afterwards $\xi=\exp[-(t-t_d-T)/\tau_{\mathrm{dec}}]$, with $\tau_{\mathrm{dec}}=2$ s and a reclamation threshold of 0.01. The normal compiler forms $Q_f+\xi(Q_d-Q_f)$, retaining the separate physical floor. In the Figure 11 example, a reflex record issued at 0.421 s with a 1 s TTL has authority $\exp[-(1.8-0.421-1)/2]\approx0.83$ at 1.8 s.

Structural guards require matching identifiers and classes, and the original relevant relations must still exist. Gates and gusts also reject newly introduced relevant relations. For absolute routes, the runtime compares the current estimate with a constant-velocity prediction from the original observation. A Mahalanobis distance above 3 fails the default drift guard. Relative buffers can follow the live entity as long as their structural guard holds.

An edge `(U2, U0, G1)` means that U2 waits for U0 at G1. The reader inserts the strongest edges first and skips an edge when a return path would close a cycle. The underlying record union is associative, commutative, and idempotent. Cycle rejection happens during readout. A newly arrived stronger edge can change a previously accepted order, so the union property alone does not establish monotonicity of every discrete action.

## Faults and controlled alternatives

[`faults.py`](../cordon/cognition/faults.py) and [`Runtime._enqueue`](../cordon/cognition/runtime.py) implement the following interventions. For the first four modes each call is selected independently with probability 0.30 by default. Setting `fault_rate=1.0` selects every call.

| Mode | Intervention |
| --- | --- |
| `shrink` | Replace proposals with isotropic body-frame magnitude-1 point masses, discard other advice, and retain downstream calibration and compilation. |
| `inject` | Append distracting text to displayed entity names while preserving identifiers. The deterministic surrogate uses structured features and cannot measure a real model's sensitivity to that wording. |
| `corrupt` | Drop alternating records and assign unknown identifiers to the remainder. The guard discards those records. |
| `latency` | Multiply sampled service time by five after dispatch. The dispatcher cannot anticipate this fault. |
| `outage` | Generate a separate link schedule per vehicle. The default 120 s horizon allocates 36 s offline in 5–10 s bursts. A budget below 5 s permits a shorter burst. Early termination observes only a prefix of the schedule. |

The [ablation matrix](ablations.md) also exposes fixed routing, last-writer-wins merging, hard expiry, frozen anchors, and individual component switches. Fixed routing uses remote reflex service when connected and onboard service otherwise, without deadline screening. Last-writer-wins retains the latest issue batch per recipient. Disabling reflex requests leaves the periodic and analytic paths available.

## Auditing events and metrics

Each row of `events.jsonl` has `type` and `time`. Join incidents and protection records by `event_id`, and join submission, preemption, resumption, retries, replies, and rejections by `job_id`. Periodic jobs have a null `event_id`. Sort by `time` when reconstructing a timeline because a single control tick processes several virtual completions.

| Record | Useful fields or interpretation |
| --- | --- |
| `event` | Subject, object, event kind, contact time, absolute deadline, estimated queue wait, and selected endpoint |
| `dispatch` | Recipients, estimated median and bound, reference token counts, and fault mode |
| `preempt`, `resume`, `retry` | Interrupted work, continued service, and extra service charged after a failed generation |
| `reply`, `reject` | Action, proposed and transformed magnitudes, acceptance, lateness, attempts, measured inference, and rejection reason. A positive infinite transformed magnitude is serialized as `null` and the geometry layer applies the class cap. |
| `hedge`, `renew`, `protection` | Initial hedge, renewal, and matching protective responses. `read_at` distinguishes control readout from virtual availability. |

**Deadline-miss rate.** The denominator is the number of dispatched event jobs that have either returned or reached their deadline. Late responses, empty or rejected results, and unavailable recipients count as misses. An incident with no eligible endpoint contributes to the event count but has no dispatched job in the denominator. `Runtime.metrics()` returns `dmr=0` and `resolved_calls=0` for an empty denominator. The [episode exporter](../cordon/experiments/episode.py) writes `dmr=null` in that case.

**Protection latency.** `mean_protection_ms` uses the earliest effective hedge or matching model response per event. A periodic response can count within one trigger interval after the event if it supplies a speed cap, a matching target buffer, or a relevant gate precedence edge for the subject. `mean_model_ms` uses matching model responses alone. Both means omit events without a corresponding response and are null when there are no samples. `unprotected` counts events missing an upper-level response. The physical floor is evaluated separately.

## Reproduce the routing example

Run this snippet from the repository root with the package installed. It requires no model weights.

```python
from cordon.cognition import RuntimeConfig, deadline, dispatch, hedge_values
from cordon.core import Event

cfg = RuntimeConfig(jitter=False)
event = Event("closing", "U0", "D2", 1.2)
budget = deadline(event, cfg)
mag, speed = hedge_values(event.ttc, cfg)
print(round(budget, 3), round(mag, 3), round(speed, 3))
for online in (True, False):
    selected = dispatch("intruder", budget, online, 0.0, cfg)
    print(selected.endpoint, round(selected.bound, 3))
```

The first line gives a 0.82 s budget, a 1.75 hedge multiplier, and a 0.8 m/s speed cap. With zero queue wait, the remote endpoint has a 0.521 s bound and wins when online. After link loss, the onboard endpoint has a 0.563 s bound. The [runtime tests](../tests/test_cognition.py) and [retry tests](../tests/test_ablation_runtime.py) cover the timed transitions.

```bash
python -m pytest -q tests/test_cognition.py tests/test_ablation_runtime.py
```
