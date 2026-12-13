"""Replay a stream through the gate, one input at a time, with an empty store at the start."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quotient.familiarity.policy import ALWAYS_FULL, Route, ThreePolicy
from quotient.familiarity.store import HistoryStore


@dataclass(frozen=True)
class ReplayResult:
    routes: np.ndarray  # Route values, one per input
    d: np.ndarray  # familiarity distance at the moment of the decision (inf for an empty store)
    outputs: np.ndarray  # the label the system returned


def replay(
    sigs: np.ndarray,
    y_full: np.ndarray,
    y_light: np.ndarray,
    policy: ThreePolicy,
    capacity: int | None,
    eligible: np.ndarray | None = None,
) -> ReplayResult:
    """Run ``policy`` over the stream in order. ``capacity=None`` keeps every record (N = all)."""
    n = len(sigs)
    store = HistoryStore(n if capacity is None else capacity, sigs.shape[1])
    routes = np.empty(n, dtype=np.int8)
    d = np.empty(n, dtype=np.float64)
    outputs = np.empty(n, dtype=np.int64)
    for i in range(n):
        d[i], neighbour_output, _ = store.nearest(sigs[i])
        route = policy.route(float(d[i]), True if eligible is None else bool(eligible[i]))
        if route is Route.FULL:
            outputs[i] = y_full[i]
            store.add(sigs[i], int(y_full[i]), route, i)
        elif route is Route.LIGHT:
            outputs[i] = y_light[i]
        else:
            outputs[i] = neighbour_output
        routes[i] = route
    return ReplayResult(routes, d, outputs)


def distance_series(sigs: np.ndarray, capacity: int | None) -> np.ndarray:
    """Familiarity distance of every input to the earlier inputs a store of this size still holds.

    Every input takes the full route, so every input enters the store. The first value is inf.
    """
    zeros = np.zeros(len(sigs), dtype=np.int64)
    return replay(sigs, zeros, zeros, ALWAYS_FULL, capacity).d


def threshold_pair(d_fit: np.ndarray, reuse_q: float, light_q: float) -> ThreePolicy:
    """Turn one declared (reuse, light) quantile pair into thresholds, from the fit-split distances.

    A reuse quantile of 0 means "no reuse", so ``tau_reuse`` is 0 and the reuse test never fires.
    """
    finite = d_fit[np.isfinite(d_fit)]
    tau_light = float(np.quantile(finite, light_q))
    tau_reuse = 0.0 if reuse_q == 0 else float(np.quantile(finite, reuse_q))
    return ThreePolicy(tau_reuse, tau_light)
