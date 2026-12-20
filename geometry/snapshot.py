from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import Entity, Weighted


@dataclass(frozen=True, slots=True, order=True)
class FrozenGeometry:
    """Immutable observation used only for absolute buffer directives."""

    center: tuple[float, ...]
    velocity: tuple[float, ...]
    extent: tuple[float, ...]
    covariance: tuple[float, ...]

    @classmethod
    def capture(cls, entity: Entity) -> FrozenGeometry:
        return cls(
            *(
                tuple(map(float, array.flat))
                for array in (entity.pos, entity.vel, entity.extent, entity.cov)
            )
        )

    def restore(self, identity: Entity) -> Entity:
        return Entity(
            identity.id,
            identity.kind,
            np.array(self.center),
            np.array(self.velocity),
            np.array(self.extent).reshape(3, 3),
            np.array(self.covariance).reshape(3, 3),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FrozenWeighted(Weighted):
    snapshot: FrozenGeometry
