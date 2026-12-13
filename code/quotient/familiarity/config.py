"""Frozen constants from protocol 02, 06 and 07, with the amendments up to v0.4.5."""

from __future__ import annotations

from dataclasses import dataclass

PROTOCOL_VERSION = "v0.4.5"
MASTER_SEED = 20261030
ALPHA = 0.01  # target false-familiar rate, protocol 07
FAMILY_ALPHA = 0.05  # 95% confidence over each family of candidates

# Protocol 07: tau_reuse and tau_light quantiles of the familiarity distance on a replay of the
# fit split, tested in this order inside each (k, N) cell. A tau_reuse quantile of 0 means no reuse.
PAIRS: tuple[tuple[float, float], ...] = (
    (0.0, 0.05),
    (0.0, 0.10),
    (0.0, 0.20),
    (0.01, 0.20),
    (0.01, 0.30),
    (0.02, 0.30),
    (0.02, 0.40),
    (0.05, 0.40),
    (0.05, 0.50),
    (0.05, 0.60),
    (0.10, 0.60),
    (0.10, 0.70),
)

# Protocol 04: W3 gate depths are the outputs of encoder layers 3, 6 and 9 of the 12-layer reference.
W3_LAYERS = (3, 6, 9)
# Protocol 02: W3 store sizes. None means "all records" of the stream.
W3_STORE_SIZES: tuple[int | None, ...] = (1_000, None)
W3_CELLS = len(W3_LAYERS) * len(W3_STORE_SIZES)  # 6
# Amendment v0.4.5: on W3 every pair of every cell is tested on its own (Bonferroni over 72).
W3_SYSTEM_FAMILY = W3_CELLS * len(PAIRS)

# Protocol 07: declared candidate counts for the baselines on W3.
B2_COSINE_THRESHOLDS = (0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, None)  # None is "never reuse"
B3_QUANTILES = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)  # plus "always light" and "never light"
SEEDS = (0, 1, 2)
BOOTSTRAP_RESAMPLES = 1_000


@dataclass(frozen=True)
class ProtocolConfig:
    """One serializable record of the settings behind a result row."""

    alpha: float = ALPHA
    family_alpha: float = FAMILY_ALPHA
    layers: tuple[int, ...] = W3_LAYERS
    store_sizes: tuple[int | None, ...] = W3_STORE_SIZES
    seeds: tuple[int, ...] = SEEDS
    master_seed: int = MASTER_SEED
    protocol_version: str = PROTOCOL_VERSION

    @property
    def system_family_size(self) -> int:
        """Declared system candidates: every pair in every (k, N) cell."""
        return len(self.layers) * len(self.store_sizes) * len(PAIRS)

    @property
    def system_delta(self) -> float:
        return self.family_alpha / self.system_family_size
