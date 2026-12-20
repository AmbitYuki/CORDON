from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from ..core import CLASSES


@dataclass(frozen=True, slots=True)
class GeometryConfig:
    radius: float = 0.14
    tracking: float = 0.045
    confidence: float = 0.95
    cap: float = 3.0
    beads: int = 16
    step: float = 0.1
    horizon: int = 20
    class_caps: dict[str, float] = field(default_factory=dict)
    spacing: float = 0.45
    margin: float = 3.0
    grid_speed: float = 2.0
    zlo: float = 0.35
    zhi: float = 4.0
    slices: int = 5
    tube: float = 0.065
    heading_threshold: float = 0.05
    max_virtuals: int = 4
    decrement: float = 0.1
    dominance: bool = True

    def __post_init__(self) -> None:
        if type(self.dominance) is not bool:
            raise ValueError("dominance must be boolean")
        for field_name in (
            "radius",
            "step",
            "spacing",
            "margin",
            "grid_speed",
            "tube",
            "heading_threshold",
            "decrement",
        ):
            value = getattr(self, field_name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field_name} must be finite and positive")
        if not isfinite(self.tracking) or self.tracking < 0:
            raise ValueError("tracking must be finite and nonnegative")
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must lie in (0, 1)")
        if not isfinite(self.zlo) or not isfinite(self.zhi) or self.zlo >= self.zhi:
            raise ValueError("invalid vertical workspace")
        if set(self.class_caps).difference(CLASSES):
            raise ValueError("unknown class in class_caps")
        for cap in (self.cap, *self.class_caps.values()):
            if not isfinite(cap) or cap < 1:
                raise ValueError("each multiplier cap must be finite and at least one")
        for field_name, minimum in (
            ("beads", 4),
            ("horizon", 1),
            ("slices", 2),
            ("max_virtuals", 0),
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field_name} must be an integer >= {minimum}")

    def cap_for(self, kind: str) -> float:
        return self.class_caps.get(kind, self.cap)
