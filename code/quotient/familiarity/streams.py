"""Near-repeat rate, repetition-rate subsampling and slices (protocol 06).

The slice definitions use a fixed separate embedding, never a system's own score.
"""

from __future__ import annotations

import numpy as np


def _near_matrix(emb: np.ndarray, cutoff: float) -> np.ndarray:
    """``A[i, j]`` is True when ``j < i`` and the cosine similarity of i and j is at least ``cutoff``."""
    sims = emb @ emb.T
    return np.tril(sims >= cutoff, k=-1)


def near_repeat_flags(emb: np.ndarray, cutoff: float) -> np.ndarray:
    """True for each input that has an earlier input at or above ``cutoff``. Embeddings are L2-normalized."""
    return _near_matrix(emb, cutoff).any(axis=1)


def near_repeat_rate(emb: np.ndarray, cutoff: float) -> float:
    return float(near_repeat_flags(emb, cutoff).mean())


def subsample_to_rate(emb: np.ndarray, target: float, cutoff: float, seed: int) -> np.ndarray:
    """Indices to keep so that the near-repeat rate drops to ``target``, in the original order.

    Near-repeats are removed at random, one at a time, until the rate of what remains reaches the
    target. A target above the natural rate is refused (protocol 06).
    """
    adj = _near_matrix(emb, cutoff)
    n = len(emb)
    natural = float(adj.any(axis=1).mean())
    if target > natural:
        raise ValueError(f"target rate {target:.3f} is above the natural rate {natural:.3f}")
    kept = np.ones(n, dtype=bool)
    count = adj.sum(axis=1).astype(np.int64)  # earlier kept near neighbours of each input
    rng = np.random.default_rng(seed)
    while True:
        flagged = np.flatnonzero(kept & (count > 0))
        if len(flagged) == 0 or len(flagged) / kept.sum() <= target:
            break
        j = int(rng.choice(flagged))
        kept[j] = False
        count[adj[:, j]] -= 1  # later inputs lose this neighbour
    return np.flatnonzero(kept)


def freeze_familiarity_cutoff(
    fit_emb: np.ndarray,
    risk_emb: np.ndarray,
    cutoffs: tuple[float, ...] = (0.70, 0.80, 0.85, 0.90, 0.95),
    min_share: float = 0.15,
) -> float | None:
    """Highest cutoff at which at least ``min_share`` of the risk-control split is familiar.

    The fit split and then the risk-control split are replayed as one stream. Returns None if no
    cutoff reaches the share (the protocol does not say what to do then, so the caller must decide).
    """
    stream = np.concatenate([fit_emb, risk_emb])
    for cutoff in sorted(cutoffs, reverse=True):
        familiar = near_repeat_flags(stream, cutoff)[len(fit_emb) :]
        if familiar.mean() >= min_share:
            return cutoff
    return None


def hard_flags(loss: np.ndarray, reference_loss: np.ndarray) -> np.ndarray:
    """Hard: the reference loss is at or above the 75th percentile of the risk-control split."""
    return loss >= np.quantile(reference_loss, 0.75)


SLICE_NAMES = ("familiar-easy", "familiar-hard", "novel-easy", "novel-hard")


def assign_slices(familiar: np.ndarray, hard: np.ndarray) -> np.ndarray:
    """Slice index 0..3 into ``SLICE_NAMES`` for each input."""
    return np.where(familiar, 0, 2) + hard.astype(np.int64)
