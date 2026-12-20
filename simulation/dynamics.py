from __future__ import annotations

from math import exp, expm1, sqrt

import numpy as np
from numpy.random import Generator

from ..core import Array
from .config import WorldConfig


def limit_norm(vectors: Array, bound: float) -> Array:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors * np.minimum(1.0, bound / np.maximum(norms, 1.0e-15))


class Wind:
    def __init__(self, rng: Generator, count: int, config: WorldConfig):
        self._rng = rng
        self._rho = exp(-config.dt / config.wind_tau)
        self._sigma = config.wind_std * sqrt(1 - self._rho**2)
        self._common = sqrt(config.wind_shared)
        self._local = sqrt(1 - config.wind_shared)
        self._limit = config.wind_limit
        self._state = rng.normal(0.0, config.wind_std, (count + 1, 3))

    def sample(self) -> Array:
        self._state = self._rho * self._state + self._rng.normal(
            0.0, self._sigma, self._state.shape
        )
        wind = self._common * self._state[0] + self._local * self._state[1:]
        return limit_norm(wind, self._limit)


class EstimationError:
    """Stationary Gaussian tracking errors for position and velocity."""

    def __init__(self, rng: Generator, count: int, config: WorldConfig):
        self._rng = rng
        self._state = rng.standard_normal((2, count, 3))
        self._scale = np.array([config.position_noise, config.velocity_noise])[:, None, None]
        if config.position_noise > 0 and config.velocity_noise > 0:
            x = config.dt * config.velocity_noise / config.position_noise
            transition = exp(-x) * np.array([[1 + x, x], [-x, 1 - x]])
        else:
            transition = exp(-config.dt / 0.4) * np.eye(2)
        eigen, basis = np.linalg.eigh(np.eye(2) - transition @ transition.T)
        self._transition = transition
        self._innovation = basis * np.sqrt(np.maximum(eigen, 0.0))

    def advance(self) -> None:
        old = self._state.reshape(2, -1)
        self._state = (
            self._transition @ old + self._innovation @ self._rng.standard_normal(old.shape)
        ).reshape(self._state.shape)

    def read(self) -> tuple[Array, Array]:
        position, velocity = self._state * self._scale
        return position, velocity


def integrate(
    position: Array,
    velocity: Array,
    thrust: Array,
    commands: Array,
    disturbance: Array,
    config: WorldConfig,
) -> tuple[Array, Array, Array]:
    """Exact zero-order-hold first-order thrust response before speed saturation."""
    dt = config.dt
    tau = config.thrust_lag
    target = limit_norm(commands, config.amax)
    residual = thrust - target
    if tau > 0:
        decay = exp(-dt / tau)
        impulse = -tau * expm1(-dt / tau)
    else:
        decay = impulse = 0.0
    next_thrust = target + residual * decay
    ideal = target + disturbance
    raw_velocity = velocity + ideal * dt + residual * impulse
    next_velocity = limit_norm(raw_velocity, config.vmax)
    step = velocity * dt + 0.5 * ideal * dt**2 + residual * tau * (dt - impulse)
    saturated = np.sum(raw_velocity**2, axis=1) > config.vmax**2
    step[saturated] = 0.5 * dt * (velocity[saturated] + next_velocity[saturated])
    return position + step, next_velocity, next_thrust
