"""The three routes and the two-threshold policy (protocol 02)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Route(IntEnum):
    FULL = 0
    LIGHT = 1
    REUSE = 2


@dataclass(frozen=True)
class ThreePolicy:
    """``d < tau_reuse`` reuses, ``tau_reuse <= d < tau_light`` goes light, otherwise full.

    An ineligible input skips reuse and uses the light/full boundary only. An empty store gives
    ``d = inf``, which is always the full route.
    """

    tau_reuse: float
    tau_light: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.tau_reuse <= self.tau_light:
            raise ValueError(f"need 0 <= tau_reuse <= tau_light, got {self.tau_reuse}, {self.tau_light}")

    def route(self, d: float, eligible: bool = True) -> Route:
        if eligible and d < self.tau_reuse:
            return Route.REUSE
        if d < self.tau_light:
            return Route.LIGHT
        return Route.FULL


ALWAYS_FULL = ThreePolicy(0.0, 0.0)  # "route nothing": also builds the distance series of a split
