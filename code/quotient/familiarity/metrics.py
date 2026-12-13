"""Quality, false-familiar rate and bootstrap intervals (protocol 07)."""

from __future__ import annotations

import numpy as np

from quotient.familiarity.config import BOOTSTRAP_RESAMPLES, MASTER_SEED
from quotient.familiarity.policy import Route


def false_familiar(routes: np.ndarray, outputs: np.ndarray, y_full: np.ndarray) -> dict:
    """The false-familiar rate counts only inputs sent to the light or reuse route.

    An input on the full route did not receive a familiar treatment, so it is not in the
    denominator. ``coverage`` is the share of all inputs that left the full route.
    """
    routed = routes != Route.FULL
    n_routed = int(routed.sum())
    n_false = int((routed & (outputs != y_full)).sum())
    return {
        "n": len(routes),
        "n_routed": n_routed,
        "n_false": n_false,
        "rate": n_false / n_routed if n_routed else float("nan"),
        "coverage": n_routed / len(routes) if len(routes) else float("nan"),
    }


def label_agreement(outputs: np.ndarray, y_full: np.ndarray) -> float:
    """The task metric: the share of inputs whose returned label is the B0 label."""
    return float((outputs == y_full).mean())


def bootstrap_ci(
    values: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = MASTER_SEED,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of the mean of ``values``, resampling inputs with replacement."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.array([values[rng.integers(0, n, n)].mean() for _ in range(resamples)])
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def bootstrap_ratio_ci(
    numerator: np.ndarray,
    denominator: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = MASTER_SEED,
    level: float = 0.95,
) -> tuple[float, float]:
    """Interval of ``sum(numerator) / sum(denominator)``, for rates whose denominator varies.

    The false-familiar rate is one: resample the inputs, then divide the false count by the routed
    count of the same resample. Resamples with an empty denominator are skipped.
    """
    rng = np.random.default_rng(seed)
    n = len(numerator)
    ratios = []
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        den = denominator[idx].sum()
        if den > 0:
            ratios.append(numerator[idx].sum() / den)
    if not ratios:
        return float("nan"), float("nan")
    tail = (1 - level) / 2
    return float(np.quantile(ratios, tail)), float(np.quantile(ratios, 1 - tail))
