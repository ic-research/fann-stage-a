"""Synthetic stream with known structure, for tests. It stands in for the cached W3 records."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticStream:
    sigs: np.ndarray  # L2-normalized signatures
    y_full: np.ndarray  # reference label
    y_light: np.ndarray  # light-path label
    is_repeat: np.ndarray  # True when the input was built as a near-repeat of an earlier one


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def make_stream(
    n: int = 600,
    dim: int = 32,
    n_classes: int = 10,
    repeat_rate: float = 0.4,
    repeat_noise: float = 0.05,
    label_change: float = 0.0,
    light_flip: float = 0.1,
    seed: int = 0,
) -> SyntheticStream:
    """Each input is new (a point near a class centre) or a near-repeat of an earlier input.

    ``label_change`` is the chance that a near-repeat has a different reference label from its
    source, which makes reuse produce false-familiar errors. ``light_flip`` is the chance that the
    light path disagrees with the reference.
    """
    rng = np.random.default_rng(seed)
    centres = _unit(rng.normal(size=(n_classes, dim)))
    sigs = np.empty((n, dim), dtype=np.float32)
    y_full = np.empty(n, dtype=np.int64)
    is_repeat = np.zeros(n, dtype=bool)
    for i in range(n):
        if i > 0 and rng.random() < repeat_rate:
            src = int(rng.integers(0, i))
            sigs[i] = _unit(sigs[src] + repeat_noise * rng.normal(size=dim))
            y_full[i] = y_full[src]
            if rng.random() < label_change:
                y_full[i] = (y_full[src] + 1 + rng.integers(0, n_classes - 1)) % n_classes
            is_repeat[i] = True
        else:
            c = int(rng.integers(0, n_classes))
            sigs[i] = _unit(centres[c] + 0.8 * rng.normal(size=dim))
            y_full[i] = c
    flip = rng.random(n) < light_flip
    y_light = np.where(flip, (y_full + 1 + rng.integers(0, n_classes - 1, n)) % n_classes, y_full)
    return SyntheticStream(sigs, y_full, y_light, is_repeat)
