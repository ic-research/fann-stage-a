"""W3 calibration phase 3, on CPU: fit the temperature, train B3b, compute the thresholds.

Fetch the phase 2 cache once, then run, from the quotient repo:

    uv run --with modal modal volume get fann-stage-a w3/cache/calibration.npz runs/familiarity/w3/
    uv run python recipes/familiarity/w3_fit.py

Writes ``fit.json`` and ``b3b_weights.npz`` next to the cache, and refuses to overwrite them:
the protocol says to compute the thresholds once, then freeze them.
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import numpy as np

from quotient.familiarity import w3_fit
from quotient.familiarity.config import MASTER_SEED, PROTOCOL_VERSION
from quotient.familiarity.w3_cache import sha256_file

# From the manifest of the full phase 2 run.
CACHE_SHA256 = "09e6acc11d602d68103f517f5853ac78f6aa8995e580e651499a5420c2d232e9"
RUN_DIR = Path("runs/familiarity/w3")


def main() -> None:
    cache = RUN_DIR / "calibration.npz"
    got = sha256_file(cache)
    if got != CACHE_SHA256:
        raise ValueError(f"{cache} has sha256 {got}, expected {CACHE_SHA256}")
    out, weights_path = RUN_DIR / "fit.json", RUN_DIR / "b3b_weights.npz"
    if out.exists() or weights_path.exists():
        raise FileExistsError(f"{out} or {weights_path} exists; phase 3 is computed once")

    with np.load(cache) as data:
        arrays = {name: data[name] for name in data.files}
    results, weights = w3_fit.fit_all(arrays)

    np.savez(weights_path, **weights)
    record = {
        "protocol": PROTOCOL_VERSION,
        "phase": "W3 calibration phase 3",
        "calibration_npz_sha256": CACHE_SHA256,
        "b3b_weights_sha256": sha256_file(weights_path),
        "seed": MASTER_SEED,
        "versions": {n: importlib.metadata.version(n) for n in ("torch", "numpy")},
        **results,
    }
    out.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
