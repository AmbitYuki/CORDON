from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math

from ..core import LATTICE

SLOTS = {
    "tier": (0, 1, 2, 3),
    "mag": LATTICE,
    "shape": ("iso", "long", "wide", "flat"),
    "frame": ("body", "heading"),
    "ttl": (0.5, 1, 2, 4),
    "mode": ("hard", "soft"),
}
ACTIONS = ("HOLD", "YIELD", "CLIMB", "SPREAD", "SIDESTEP")
TokenIds = tuple[int, ...]
Logits = Callable[[TokenIds, TokenIds], Sequence[float]]


def normalize(probs: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(p) for p in probs)
    if len(values) != len(LATTICE) or not all(math.isfinite(p) and p >= 0 for p in values):
        raise ValueError("expected 21 non-negative finite magnitude probabilities")
    scale = max(values)
    if scale <= 0.0:
        raise ValueError("the magnitude distribution has no support")
    try:
        total = math.fsum(values)
    except OverflowError:
        values = tuple(p / scale for p in values)
        total = math.fsum(values)
    return tuple(p / total for p in values)


def quantile(probs: Sequence[float], epsilon: float = 0.1) -> float:
    """Return the left inverse of the lattice CDF at probability 1-epsilon."""
    if not 0.0 <= epsilon < 1.0:
        raise ValueError("epsilon must be in [0,1)")
    mass = normalize(probs)
    if epsilon == 0.0:
        return max(v for v, p in zip(LATTICE, mass) if p > 0)
    for i, value in enumerate(LATTICE):
        if math.fsum(mass[i + 1 :]) <= epsilon:
            return value
    return LATTICE[-1]


def masked_softmax(logits: Sequence[float]) -> tuple[float, ...]:
    scores = tuple(float(x) for x in logits)
    if not scores or any(math.isnan(x) or x == math.inf for x in scores):
        raise ValueError("invalid masked logits")
    largest = max(scores)
    if largest == -math.inf:
        raise ValueError("all legal completions have zero mass")
    weights = tuple(math.exp(x - largest) for x in scores)
    total = math.fsum(weights)
    return tuple(x / total for x in weights)


@dataclass(slots=True)
class _Node:
    children: dict[int, _Node] = field(default_factory=dict)
    value: int | None = None


class TokenTrie:
    """A prefix-free token grammar for one finite JSON slot, including its delimiter."""

    def __init__(self, paths: Sequence[TokenIds], aliases: Mapping[TokenIds, int] | None = None):
        if not paths:
            raise ValueError("empty slot vocabulary")
        self.paths = tuple(tuple(path) for path in paths)
        self._root = _Node()
        for i, path in enumerate(self.paths):
            self._insert(path, i)
        for path, i in (aliases or {}).items():
            self._insert(path, i)

    def _insert(self, path: TokenIds, value: int) -> None:
        if not path or not 0 <= value < len(self.paths):
            raise ValueError("invalid path or slot index")
        here = self._root
        for token in path:
            if here.value is not None:
                raise ValueError("value prefixes another value; include a delimiter")
            here = here.children.setdefault(token, _Node())
        if here.value is not None or here.children:
            raise ValueError("ambiguous or duplicate token sequence")
        here.value = value

    def distribution(self, prefix: TokenIds, score: Logits) -> tuple[float, ...]:
        mass = [0.0] * len(self.paths)
        stack = [(self._root, prefix, 1.0)]
        while stack:
            node, context, prob = stack.pop()
            if node.value is not None:
                mass[node.value] += prob
                continue
            allowed = tuple(node.children)
            if len(allowed) == 1:
                branch = (1.0,)
            else:
                branch = masked_softmax(score(context, allowed))
                if len(branch) != len(allowed):
                    raise ValueError("expected one logit per legal token")
            for token, weight in reversed(tuple(zip(allowed, branch))):
                if weight > 0.0:
                    stack.append((node.children[token], context + (token,), prob * weight))
        total = math.fsum(mass)
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("invalid probability mass")
        return tuple(p / total for p in mass)
