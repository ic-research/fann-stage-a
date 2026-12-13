"""History store with exact nearest-neighbour search and FIFO eviction (protocol 02)."""

from __future__ import annotations

import numpy as np

from quotient.familiarity.policy import Route


class HistoryStore:
    """Keeps the signature, the route and the output of past inputs that took the full route.

    Signatures must be L2-normalized, so the dot product is the cosine similarity. The store starts
    empty, and the oldest record leaves first when it is full.
    """

    def __init__(self, capacity: int, dim: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = int(capacity)
        self._sigs = np.zeros((self.capacity, dim), dtype=np.float32)
        self._outputs = np.full(self.capacity, -1, dtype=np.int64)
        self._ids = np.full(self.capacity, -1, dtype=np.int64)
        self._next = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, sig: np.ndarray, output: int, route: Route, item_id: int = -1) -> None:
        """Store one record. Only full-route inputs may enter (protocol 02, v0.2)."""
        if route is not Route.FULL:
            raise ValueError("only full-route inputs enter the history store")
        self._sigs[self._next] = sig
        self._outputs[self._next] = output
        self._ids[self._next] = item_id
        self._next = (self._next + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def nearest(self, sig: np.ndarray) -> tuple[float, int, int]:
        """Return ``(d, output, id)`` of the closest stored signature, ``d = 1 - cosine``.

        An empty store returns ``(inf, -1, -1)``.
        """
        if self._size == 0:
            return float("inf"), -1, -1
        sims = self._sigs[: self._size] @ sig
        j = int(np.argmax(sims))
        return max(0.0, 1.0 - float(sims[j])), int(self._outputs[j]), int(self._ids[j])
