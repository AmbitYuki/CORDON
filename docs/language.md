# From a scene to a calibrated buffer

[Architecture](architecture.md) · [Local Qwen inference](qwen.md) · [Calibration](calibration.md) · [Language baselines](llm_baselines.md)

A CORDON proposal carries two different pieces of information. The JSON record contains one selected magnitude. The accompanying probability vector gives the mass assigned to **all 21 admissible magnitudes**. The controller can use a tail quantile of that vector even when the selected value is small.

A recorded [1.5B checkpoint run](../examples/inference/paths15/cordon.json) illustrates the distinction. For building `S1`, the most likely value was 1.0 with probability 0.4271. The 90th percentile was 3.0. Applying the building factor of 1.08 gave a magnitude of 3.24 in the reply log. The decoder's upper bound of 3.0 applies before calibration. The [geometry compiler](geometry.md) applies its own bounds to the resulting matrix.

## Inspect one encounter without weights

Run this example from the repository root after installing the project. A vehicle and an intruder approach at a relative speed of 2 m/s. Their centers start 2.6 m apart and the intruder has a radius of 0.2 m. The contact estimate is therefore 1.2 s.

```python
import numpy as np

from cordon.core import Entity, Event, Scene
from cordon.language import SurrogateBackend, quantile, time_to_contact

eye = np.eye(3)
ego = Entity(
    "U0", "uav", np.array([0.0, 0.0, 1.5]), np.array([1.0, 0.0, 0.0]),
    0.02 * eye, 0.0025 * eye,
)
intruder = Entity(
    "D2", "intruder", np.array([2.6, 0.0, 1.5]), np.array([-1.0, 0.0, 0.0]),
    0.04 * eye, 0.0025 * eye,
)
scene = Scene(12.4, {"U0": ego, "D2": intruder}, {"U0": np.array([20.0, 0.0, 1.5])})
event = Event("closing", "U0", "D2", time_to_contact(ego, intruder))
backend = SurrogateBackend()
result = backend.propose(scene, event, "remote")
proposal, = result.proposals
print(result.action, proposal.token.mag, quantile(proposal.probs, 0.1))
print(backend.last_audit.output_json)
```

The first line prints `SIDESTEP 1.5 1.7`. Both magnitudes are pre-calibration values. The paper's Figure 10 follows a different distribution, with a mode of 1.7, a quantile of 1.9 and a calibrated magnitude of 2.261. The [worked example](../cordon/experiments/audit.py) reconstructs that calculation separately.

| Paper reference | Implementation | What to inspect |
| --- | --- | --- |
| Appendix A.1, Eq. (7) | [scene.py](../cordon/language/scene.py) | Contact estimate, class weights, ranking, truncation and rounding |
| Appendix A.2, Eq. (11) | [grammar.py](../cordon/language/grammar.py) and [decoder.py](../cordon/language/decoder.py) | Conditional probabilities at legal branches and mass of each complete choice |
| Appendix A.2, Eq. (12) | [quantile](../cordon/language/grammar.py) | Generalized inverse of a discrete distribution |
| Appendix A.4, Figures 10 and 11 | [request.py](../cordon/language/request.py) and [parser.py](../cordon/language/parser.py) | Full and local prompts, response schemas and identity checks |
| Model interface | [surrogate.py](../cordon/language/surrogate.py) and [transformers_backend.py](../cordon/language/transformers_backend.py) | Endpoint, model input, response and per-entity probabilities |

## Which entities reach the prompt?

Let $r=p_i-m_k$ and $v=v_i-\dot m_k$ denote relative position and velocity. The entity extent matrix $E_k$ defines a normalized distance under a local constant-velocity prediction.

$$
s(t)=\sqrt{(r+tv)^\top E_k^{-1}(r+tv)}.
$$

The code estimates the closing rate from two points on that prediction. It uses the same observation at both points, avoiding a difference between independently noisy frames. With $d=0.01$ s, the time to contact (TTC) is

$$
\tau_{ik} =
\begin{cases}
0 & s(0)\le 1,\\
\dfrac{s(0)-1}{\max\big(10^{-6}, [s(-d)-s(d)]/(2d)\big)} & s(0)>1.
\end{cases}
$$

The estimate extrapolates the current closing rate. A tangential pass can trigger a warning even if the predicted path ultimately misses the object.

| Request | Observer set | Visibility and response |
| --- | --- | --- |
| Periodic deliberation | Controlled vehicles, excluding each entity's own observation | Use the shortest TTC over observers. Keep the top eight entities by default and request one record per retained ID. |
| Event routed to deliberation | Same global observers | Retain the full response format and include the event target when it is visible. |
| Remote or onboard reflex | The event subject | Place the target first, show at most three nearby entities including the target, and request one action and one buffer for that target. An absent target yields an empty constrained reply. |
| `no_salience` | Same observers as the corresponding task | Serialize all eligible global entities in observation order. Preserve the compact reflex request. |

For global selection, the score is $w_c/(\tau_k+0.5)$ where $\tau_k=\min_i\tau_{ik}$. Ties break by ID. The payload includes counts by class for omitted entities, relations touching visible entities, and up to eight recent events for global requests. Positions, velocities and projected radii use one decimal place. Gates add the aperture and normal, and gust zones add a disturbance vector. The physical constraints still use the full numerical scene.

The system instruction and serialized observation occupy separate chat messages. Passing `annotations={"D2": "..."}` sets a name field limited to 256 characters. Entity IDs control matching. An annotation cannot rename an entity in the parser.

## The response grammar

The constrained decoder fixes the entity order, IDs, field names and punctuation. For each entity it fills the following slots in order.

| Slot | Allowed values | Interpretation |
| --- | --- | --- |
| `tier` | 0, 1, 2, 3 | Hazard priority |
| `mag` | 1.0 through 3.0 in steps of 0.1 | Magnitude multiplier, with index zero representing 1.0 |
| `shape` | `iso`, `long`, `wide`, `flat` | Relative axis lengths |
| `frame` | `body`, `heading` | Object frame or heading frame |
| `ttl` | 0.5, 1, 2, 4 | Time to live in seconds |
| `mode` | `hard`, `soft` | Planner treatment of the semantic constraint |

A reflex reply starts with an action selected from `HOLD`, `YIELD`, `CLIMB`, `SPREAD` and `SIDESTEP`. Deliberation can additionally propose a speed cap, an altitude floor, precedence triples and a route hint. To make the candidate set finite, the decoder offers a null value or a discrete set of speeds and altitudes, and can select an ID-ordered gate queue. It offers a gate-center waypoint only for a single vehicle with a visible gate. The parser accepts up to eight 3D route points from an external source.

### From token scores to value probabilities

The decoder encodes each candidate as a JSON value followed by its delimiter. This makes the candidate token paths prefix-free. At a prefix $h$ with legal next tokens $A(h)$ and logits $z$, the conditional probability of the next token is

$$
P(t\mid h)=\frac{\exp(z_t)}{\sum_{a\in A(h)}\exp(z_a)},\qquad t\in A(h).
$$

A forced token has probability one and needs no scoring call. At a branch, the implementation subtracts the maximum legal logit for numerical stability. It multiplies conditional probabilities along each complete path and adds the mass of paths representing the same value. The local adapter currently supplies one canonical path per value. Later fields condition on the most probable complete choice. For `mag` the decoder also retains all 21 masses.

**An equal-logit check.** With character tokens, the first digit of a magnitude can be 1, 2 or 3. Equal logits give each a probability of $1/3$. The first two branches each have ten possible tenths. After 3, the only legal tenth is 0. Thus 1.0 through 2.9 each receive $1/30$ while 3.0 receives $1/3$. A decoder treating the 21 strings as a flat uniform vocabulary would fail this test.

### Quantiles and replay

For $0\le\epsilon<1$, `quantile(probs, epsilon)` selects the smallest lattice value whose strictly larger tail has probability at most $\epsilon$.

$$
q_{1-\epsilon}=\min\left\{x\in\mathcal L:\sum_{v\in\mathcal L,\,v>x}P(v)\le\epsilon\right\}.
$$

The routine normalizes nonnegative weights and rejects nonfinite entries, zero total mass and incorrect dimensions. The reply parser rejects duplicate JSON keys, repeated eligible IDs, invalid numbers and values outside the slot vocabulary. It discards unknown IDs, then the request validator checks that the retained records match the requested IDs in order.

With only a JSON record, the parser assigns a unit point mass at the reported magnitude. That convention also applies to successful `no_grammar` replies. Preserve `laws` when saving a trace for calibration or sensitivity analysis. The following check reads the recorded example from the opening paragraph without loading a model.

```python
import json
from pathlib import Path

from cordon.core import LATTICE
from cordon.language import quantile

record = json.loads(Path("examples/inference/paths15/cordon.json").read_text("utf-8"))
mass = record["last_audit"]["laws"]["S1"]
mode = LATTICE[max(range(len(mass)), key=mass.__getitem__)]
published = next(b for b in record["replies"][0]["buffers"] if b["id"] == "S1")
print(mode, quantile(mass, 0.1), published["mag"])
```

The expected output is `1.0 3.0 3.24`. The [0.5B example](../examples/inference/paths/cordon.json) selected a different mode for the same building. Both runs reached the same upper quantile.

## Deterministic surrogate

The default backend constructs a discrete Gaussian over the legal lattice. For urgency $u=\max(0,1-\tau/3)$, it sets the center to $b+gu$ and the width to $\sigma f(1+0.18u)$. The endpoint factor $f$ is 1.00 for deliberation, 1.08 for remote reflex and 1.18 for onboard reflex. These are explicit engineering choices. The implementation does not fit them to the paper's aggregate scores.

| Class | Salience weight | Base tier | $b$ | $g$ | $\sigma$ | Shape and frame | TTL (s) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| building | 1.00 | 1 | 1.05 | 0.05 | 0.060 | iso / body | 4 |
| ground | 1.30 | 2 | 1.16 | 0.14 | 0.085 | long / heading | 2 |
| intruder | 2.00 | 3 | 1.32 | 0.30 | 0.135 | long / heading | 1 |
| gate | 1.20 | 1 | 1.00 | 0.00 | 0.045 | iso / body | 2 |
| gust | 1.50 | 2 | 1.12 | 0.13 | 0.085 | wide / body | 1 |
| uav | 0.85 | 1 | 1.02 | 0.07 | 0.050 | iso / body | 1 |

When $u>0.65$, the tier increases by one up to a maximum of three. The surrogate emits soft semantic constraints. The geometry module independently constructs hard physical constraints. Gate records remain available for calibration, while the runtime uses gate precedence for coordination and skips gate buffer inflation.

The surrogate reads class, TTC and endpoint. It ignores free-text names. An injection experiment on this backend checks field handling only. Use pretrained weights to measure model behavior under adversarial labels.

## Switch to a local checkpoint

Install the optional dependencies with `python -m pip install -e '.[models]'` and follow the [checkpoint instructions](qwen.md). With the 7B checkpoint available and `scene` and `event` from the first example, run the following code in the same Python session.

```python
from cordon.language import TransformersBackend

model = TransformersBackend({"remote": "./weights/Qwen2.5-7B-Instruct"})
model.preflight()
reply = model.propose(scene, event, "remote")
audit = model.last_audit.as_dict()
print(audit["prompt_tokens"], audit["output_tokens"], audit["evaluations"])
```

The [paper profile](../configs/qwen.toml) assigns four logical roles, including two NF4 endpoints. The older [three-role profile](../configs/local_models.toml) uses unquantized weights. A backend instance reuses a loaded model for matching paths and precision. Within each request it can reuse the common prefix of two branches through a cropped key/value cache. It recomputes the prefix when cropping is unavailable, and checks the decoded JSON against the selected values.

`last_audit` holds the latest input, output, probabilities and counters. Save each record before dispatching the next request if you need a full trace. Wall-clock scoring depends on tokenization and hardware. The scheduler separately models service latency in simulation time.

Run the model-free regression tests with the `test` extra installed.

```bash
python -m pytest -q tests/test_language.py tests/test_language_transformers.py
```

The tests cover ranking, probability boundaries, structured parsing, conditional branch scores, cache cropping and errors. When changing the model, record the exact model and tokenizer revisions, hardware and precision. Refit the class factors on an independent calibration set before interpreting coverage.
