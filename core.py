from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Vec = tuple[float, float, float]
Edge = tuple[str, str, str]
CLASSES = ("building", "ground", "intruder", "gate", "gust", "uav")
LATTICE = tuple(i / 10 for i in range(10, 31))


@dataclass(frozen=True, slots=True)
class Entity:
    id: str
    kind: str
    pos: Array
    vel: Array
    extent: Array
    cov: Array
    acc: Array = field(default_factory=lambda: np.zeros(3))
    vel_cov: Array = field(default_factory=lambda: np.zeros((3, 3)))
    acc_cov: Array = field(default_factory=lambda: np.zeros((3, 3)))
    normal: Array = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    aperture: float = 0.0
    gust: Array = field(default_factory=lambda: np.zeros(3))


@dataclass(frozen=True, slots=True)
class Event:
    kind: str
    subject: str
    object: str
    ttc: float
    severity: str = "high"


@dataclass(frozen=True, slots=True)
class Scene:
    time: float
    entities: dict[str, Entity]
    goals: dict[str, Array]
    relations: tuple[Edge, ...] = ()
    events: tuple[Event, ...] = ()


@dataclass(frozen=True, slots=True)
class Token:
    id: str
    tier: int
    mag: float
    shape: str
    frame: str
    ttl: float
    mode: str


@dataclass(frozen=True, slots=True)
class Proposal:
    token: Token
    probs: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Reply:
    proposals: tuple[Proposal, ...] = ()
    action: str | None = None
    speed_cap: float | None = None
    alt_floor: float | None = None
    precedence: tuple[Edge, ...] = ()
    route: tuple[Vec, ...] = ()


@dataclass(frozen=True, slots=True)
class Weighted:
    token: Token
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class Effective:
    buffers: tuple[Weighted, ...]
    speed_cap: float
    alt_floor: float
    precedence: tuple[Edge, ...] = ()
    route: tuple[Vec, ...] = ()


@dataclass(frozen=True, slots=True)
class Obstacle:
    id: str
    kind: str
    pos: Array
    vel: Array
    acc: Array
    q: Array
    floor: bool = True
    hard: bool = True
    tier: int = 0
    future_q: Array | None = None
