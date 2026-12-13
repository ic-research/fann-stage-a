"""W2 quick check: can SpeciesNet's earlier answers be reused on CCT-20? Fit split only.

A screening step, not a protocol result. Photos arrive in capture order. A photo reuses the label of
its nearest stored photo when their distance (1 - cosine) is at most the threshold; otherwise it
runs the full model and enters the store (full-route records only, first in first out).

The rule below was fixed before any result was seen.
"""

from __future__ import annotations

import numpy as np

GO_COVERAGE = 0.30  # share of photos that reuse an earlier answer
GO_DISAGREEMENT = 0.005  # share of reused photos whose label differs from the full model's
GO_SAVING = 0.20  # model time saved, after the gate's own overhead
STORE_SIZES = (1000, None)
QUANTILES = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80)


def nearest_earlier(signatures: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Distance from each row to its nearest earlier row. The first row has none (inf)."""
    n = len(signatures)
    out = np.full(n, np.inf)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sims = signatures[start:end] @ signatures[:end].T
        for row, i in enumerate(range(start, end)):
            if i:
                out[i] = 1.0 - sims[row, :i].max()
    return out


def replay_reuse(
    signatures: np.ndarray, labels: np.ndarray, threshold: float, store_size: int | None
) -> tuple[int, int]:
    """(photos reused, reused photos whose label differs from their own full-model label)."""
    capacity = len(signatures) if store_size is None else store_size
    store = np.empty((capacity, signatures.shape[1]), dtype=signatures.dtype)
    stored_labels = np.empty(capacity, dtype=labels.dtype)
    count = head = reused = wrong = 0
    for x, label in zip(signatures, labels, strict=True):
        if count:
            sims = store[:count] @ x
            best = int(sims.argmax())
            if 1.0 - sims[best] <= threshold:
                reused += 1
                wrong += int(stored_labels[best] != label)
                continue
        store[head], stored_labels[head] = x, label
        head = (head + 1) % capacity
        count = min(count + 1, capacity)
    return reused, wrong


def saving(coverage: float, full_ms: float, prefix_ms: float, gate_ms: float) -> float:
    """Model time saved against always running the full model."""
    return (coverage * (full_ms - prefix_ms) - gate_ms) / full_ms


def passes(point: dict) -> bool:
    return (
        point["coverage"] >= GO_COVERAGE
        and point["disagreement"] <= GO_DISAGREEMENT
        and point["saving"] >= GO_SAVING
    )
