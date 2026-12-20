from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from cordon.core import CLASSES, LATTICE, Proposal, Token
from cordon.storage import atomic_text
from .search import SearchResult, Trial


def encode_number(value: float) -> float | str:
    return "inf" if value == math.inf else value


def validate_factors(factors: Mapping[str, float]) -> None:
    for kind, factor in factors.items():
        if kind not in CLASSES or math.isnan(factor) or factor <= 0:
            raise ValueError(f"invalid conformal factor for {kind!r}: {factor!r}")


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    seed: int
    index: int
    proposal: Proposal
    oracle: float
    rollouts: int = 10
    trials: tuple[Trial, ...] = ()
    source: str = "probe"

    def __post_init__(self) -> None:
        if self.source not in {"probe", "scene3d", "custom"}:
            raise ValueError("unknown calibration source")
        if self.kind not in CLASSES:
            raise ValueError("unknown calibration class")
        if self.seed < 0 or self.index < 0 or self.rollouts < 1:
            raise ValueError("invalid seed, index or rollout count")
        if self.oracle not in LATTICE and self.oracle != math.inf:
            raise ValueError("oracle magnitude must be on the lattice or +inf")
        probs = self.proposal.probs
        if (
            len(probs) != len(LATTICE)
            or any(not math.isfinite(p) or p < 0 for p in probs)
            or not math.isclose(sum(probs), 1, rel_tol=1e-6)
        ):
            raise ValueError("expected a probability law on the full magnitude lattice")
        if self.trials:
            if len({m for m, _ in self.trials}) != len(self.trials):
                raise ValueError("duplicate trial magnitude")
            if any(m not in LATTICE or not math.isfinite(c) for m, c in self.trials):
                raise ValueError("invalid trial")
            first = min((m for m, c in self.trials if c >= 0), default=math.inf)
            if first != self.oracle:
                raise ValueError("inconsistent oracle magnitude and trial trace")

    @property
    def key(self) -> tuple[str, int, int]:
        return self.kind, self.seed, self.index

    @property
    def monotone(self) -> bool | None:
        return SearchResult(self.oracle, self.trials).monotone

    def to_dict(self) -> dict:
        result = asdict(self)
        result["oracle"] = encode_number(self.oracle)
        return result

    @classmethod
    def from_dict(cls, row: dict) -> Record:
        proposal = row["proposal"]
        return cls(
            kind=row["kind"],
            seed=row["seed"],
            index=row["index"],
            proposal=Proposal(Token(**proposal["token"]), tuple(proposal["probs"])),
            oracle=float(row["oracle"]),
            rollouts=row["rollouts"],
            trials=tuple((mag, value) for mag, value in row["trials"]),
            source=row.get("source", "probe"),
        )


def unique_records(records: Iterable[Record]) -> list[Record]:
    rows = list(records)
    if not rows:
        raise ValueError("at least one record is required")
    if len({r.key for r in rows}) != len(rows):
        raise ValueError("duplicate calibration key (kind, seed, index)")
    return rows


def _write(path: str | Path, data: dict) -> None:
    destination = Path(path)
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    atomic_text(destination, encoded + "\n")


def save_records(path: str | Path, records: Iterable[Record]) -> None:
    _write(path, {"version": 1, "records": [r.to_dict() for r in unique_records(records)]})


def load_records(path: str | Path) -> list[Record]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("version") != 1:
        raise ValueError("unsupported calibration record version")
    return unique_records(Record.from_dict(d) for d in payload["records"])


def save_factors(path: str | Path, factors: Mapping[str, float]) -> None:
    validate_factors(factors)
    _write(path, {key: encode_number(value) for key, value in sorted(factors.items())})


def load_factors(path: str | Path) -> dict[str, float]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {key: float(value) for key, value in payload.items()}
    validate_factors(result)
    return result
