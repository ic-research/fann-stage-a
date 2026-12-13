"""W3 calibration phase 4, on CPU: evaluate every candidate on the risk-control split and select.

Needs, in ``runs/familiarity/w3/``: the phase 2 cache, the phase 3 outputs and the timings.
From the quotient repo:

    uv run python recipes/familiarity/w3_select.py

Writes ``select.json`` and refuses to overwrite it.
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import numpy as np

from quotient.familiarity import w3_select
from quotient.familiarity.config import PROTOCOL_VERSION
from quotient.familiarity.w3_cache import sha256_file

CACHE_SHA256 = "09e6acc11d602d68103f517f5853ac78f6aa8995e580e651499a5420c2d232e9"
RUN_DIR = Path("runs/familiarity/w3")


def main() -> None:
    out = RUN_DIR / "select.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; the thresholds are selected once")
    cache, weights_path = RUN_DIR / "calibration.npz", RUN_DIR / "b3b_weights.npz"
    fit = json.loads((RUN_DIR / "fit.json").read_text())
    timings = json.loads((RUN_DIR / "timings.json").read_text())
    for path, expected in ((cache, CACHE_SHA256), (weights_path, fit["b3b_weights_sha256"])):
        got = sha256_file(path)
        if got != expected:
            raise ValueError(f"{path} has sha256 {got}, expected {expected}")
    if timings["smoke"]:
        raise ValueError("the timings file is from a smoke run")

    with np.load(cache) as data:
        arrays = {name: data[name] for name in data.files}
    with np.load(weights_path) as data:
        weights = {name: data[name] for name in data.files}

    record = {
        "protocol": PROTOCOL_VERSION,
        "phase": "W3 calibration phase 4",
        "cost_label": "simulated cost",
        "inputs": {
            "calibration_npz_sha256": CACHE_SHA256,
            "fit_json_sha256": sha256_file(RUN_DIR / "fit.json"),
            "b3b_weights_sha256": fit["b3b_weights_sha256"],
            "timings_json_sha256": sha256_file(RUN_DIR / "timings.json"),
        },
        "versions": {n: importlib.metadata.version(n) for n in ("torch", "numpy")},
        **w3_select.select_all(arrays, fit, weights, timings["median_ms"]),
    }
    out.write_text(json.dumps(record, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
