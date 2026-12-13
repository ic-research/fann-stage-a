"""Simulated request cost (protocol 07). Relative units until the E5 serving measurement exists.

The gate cost and the reference prefix up to depth ``k`` are charged on every input. A full-route
input continues the reference model from depth ``k``, so it does not run the prefix again.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quotient.familiarity.policy import Route


@dataclass(frozen=True)
class CostModel:
    full: float  # the whole reference model, B0
    light: float  # the light path
    prefix: float  # the reference model up to depth k
    gate: float  # signature, lookup and store upkeep, at this k and store size
    reuse: float = 0.0  # returning a stored output does no new model pass

    def per_input(self, routes: np.ndarray) -> np.ndarray:
        """Cost of each input, gate and prefix included."""
        by_route = np.array([self.full - self.prefix, self.light, self.reuse])  # indexed by Route
        return self.gate + self.prefix + by_route[routes]

    def saving_vs_full(self, routes: np.ndarray) -> float:
        """One minus the mean cost over the B0 cost. Negative when the gate costs more than it saves."""
        return float(1.0 - self.per_input(routes).mean() / self.full)


def route_counts(routes: np.ndarray) -> dict[str, int]:
    return {r.name.lower(): int((routes == r).sum()) for r in Route}
