from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .grammar import ACTIONS, SLOTS, Logits, TokenIds, TokenTrie
from .request import Request, gate_edges
from .scene import compact_json


@dataclass(frozen=True, slots=True)
class Decoded:
    text: str
    laws: dict[str, tuple[float, ...]]
    tokens: TokenIds
    evaluations: int


class _Writer:
    def __init__(self, encode: Callable[[str], TokenIds], logits: Logits, prompt: TokenIds):
        self.encode = encode
        self.logits = logits
        self.prompt = prompt
        self.tokens: TokenIds = ()
        self.parts: list[str] = []
        self.evaluations = 0

    def _score(self, context: TokenIds, allowed: TokenIds) -> Sequence[float]:
        self.evaluations += 1
        return self.logits(context, allowed)

    def literal(self, text: str) -> None:
        self.parts.append(text)
        self.tokens += tuple(self.encode(text))

    def choice(self, options: Sequence, delimiter: str) -> tuple[float, ...]:
        strings = tuple(compact_json(v) + delimiter for v in options)
        grammar = TokenTrie([tuple(self.encode(text)) for text in strings])
        mass = grammar.distribution(self.prompt + self.tokens, self._score)
        i = max(range(len(mass)), key=mass.__getitem__)
        self.tokens += grammar.paths[i]
        self.parts.append(strings[i])
        return mass

    def record(self, key: str, reflex: bool) -> tuple[float, ...]:
        self.literal("{")
        if reflex:
            self.literal('"action":')
            self.choice(ACTIONS, ",")
        self.literal('"id":' + compact_json(key) + ",")
        law = ()
        for name, choices in SLOTS.items():
            self.literal(compact_json(name) + ":")
            mass = self.choice(choices, "}" if name == "mode" else ",")
            if name == "mag":
                law = mass
        return law

    def extras(self, req: Request) -> None:
        self.literal('],"speed_cap":')
        self.choice((None, 0.6, 1.0, 1.4, 1.6, 2.0), ",")
        self.literal('"alt_floor":')
        self.choice((None, 0.6, 1.0, 1.2, 1.6, 2.0), ",")
        self.literal('"precedence":')
        edges = gate_edges(req)
        self.choice(([], edges) if edges else ([],), ",")
        self.literal('"route_hint":')
        centers = [row["pos"] for row in req.records if row["cls"] == "gate"]
        self.choice(
            ([], [centers[0]]) if len(req.payload["fleet"]) == 1 and centers else ([],), "}"
        )


def constrained_decode(
    req: Request, prompt: TokenIds, encode: Callable[[str], TokenIds], logits: Logits
) -> Decoded:
    """Run Eq. 11 over forced syntax and the branching tokens of each valid slot."""
    writer = _Writer(encode, logits, prompt)
    laws = {}
    if not req.ids:
        writer.literal("[]")
    elif req.local:
        (key,) = req.ids
        laws[key] = writer.record(key, True)
    else:
        writer.literal('{"buffers":[')
        for i, key in enumerate(req.ids):
            if i:
                writer.literal(",")
            laws[key] = writer.record(key, False)
        writer.extras(req)
    return Decoded("".join(writer.parts), laws, writer.tokens, writer.evaluations)
