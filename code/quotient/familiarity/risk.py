"""Threshold selection by risk control (protocol 07).

The risk is the false-familiar rate: among the inputs a candidate routes away from the full route,
the share whose output differs from B0. A candidate is eligible when the one-sided Clopper-Pearson
upper bound on that rate is at most ``alpha``, at the significance the protocol sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, lgamma, log, log1p


def binom_cdf(e: int, n: int, p: float) -> float:
    """P(X <= e) for X ~ Binomial(n, p), summed in log space so that large n stays exact."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if e >= n else 0.0
    logs = [
        lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log1p(-p)
        for i in range(e + 1)
    ]
    top = max(logs)
    return min(1.0, exp(top) * sum(exp(x - top) for x in logs))


def cp_upper(e: int, n: int, delta: float) -> float:
    """One-sided Clopper-Pearson upper bound on a rate: ``e`` errors in ``n``, significance ``delta``."""
    if n <= 0 or e >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if binom_cdf(e, n, mid) > delta:  # the CDF falls as p grows
            lo = mid
        else:
            hi = mid
    return hi


def min_routed_for_zero_errors(alpha: float, delta: float) -> int:
    """Smallest routed count whose bound is at most ``alpha`` with zero observed errors."""
    n = 1
    while cp_upper(0, n, delta) > alpha:
        n += 1
    return n


@dataclass(frozen=True)
class Candidate:
    """One declared candidate, evaluated on the risk-control replay."""

    name: str
    n_routed: int  # inputs sent to the light or reuse route
    n_false: int  # of those, outputs that differ from B0
    saving: float  # simulated cost saving against B0 (relative units until E5)


@dataclass(frozen=True)
class Selection:
    """The chosen candidate, or None for "route nothing", with the reason in words."""

    index: int | None
    reason: str
    eligible: tuple[int, ...]
    bound: float | None = None


def _best(cands: list[Candidate], idx: list[int]) -> int | None:
    routing = [i for i in idx if cands[i].n_routed > 0]
    if not routing:
        return None
    return max(routing, key=lambda i: (cands[i].saving, -i))  # ties go to the earlier candidate


def select_fixed_sequence(cands: list[Candidate], alpha: float, delta: float) -> Selection:
    """Fixed-sequence testing along the declared order: stop at the first bound above ``alpha``.

    The W3 system no longer uses this (amendment v0.4.5). It remains the W2 system's rule.

    The candidates before that point are eligible, so no correction is needed inside the sequence.
    A candidate that routes nothing is eligible and does not stop the sequence.
    """
    eligible: list[int] = []
    for i, c in enumerate(cands):
        if c.n_routed > 0 and cp_upper(c.n_false, c.n_routed, delta) > alpha:
            break
        eligible.append(i)
    best = _best(cands, eligible)
    if best is None:
        return Selection(None, "no candidate routed inputs within the bound; route nothing", tuple(eligible))
    chosen = cands[best]
    return Selection(best, "selected", tuple(eligible), cp_upper(chosen.n_false, chosen.n_routed, delta))


def select_bonferroni(
    cands: list[Candidate], alpha: float, family_alpha: float = 0.05, family_size: int | None = None
) -> Selection:
    """Bonferroni: each candidate is tested on its own at ``family_alpha / family_size``.

    ``family_size`` is the whole declared family, by default ``len(cands)``. The W3 system passes the
    12 pairs of one cell with a family size of 72 (amendment v0.4.5), and gets one choice per cell.
    """
    size = len(cands) if family_size is None else family_size
    if size < len(cands):
        raise ValueError("the declared family cannot be smaller than the candidates tested")
    delta = family_alpha / size
    eligible = [
        i for i, c in enumerate(cands) if c.n_routed == 0 or cp_upper(c.n_false, c.n_routed, delta) <= alpha
    ]
    best = _best(cands, eligible)
    if best is None:
        return Selection(None, "no candidate routed inputs within the bound; route nothing", tuple(eligible))
    chosen = cands[best]
    return Selection(best, "selected", tuple(eligible), cp_upper(chosen.n_false, chosen.n_routed, delta))
