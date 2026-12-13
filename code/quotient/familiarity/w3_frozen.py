"""Calibration phase 6 for W3: the frozen configuration, and the guard on the test stream.

Protocol 06: the code that reads the test stream must refuse to run unless the frozen configuration
file exists and the model hashes match the manifest. Call :func:`require_frozen` first.
"""

from __future__ import annotations

import json
from pathlib import Path

from quotient.familiarity.config import SEEDS, W3_LAYERS, W3_STORE_SIZES
from quotient.familiarity.w3_cache import SPLITS_FILE_SHA256, WEIGHTS_SHA256, sha256_file

WORKLOAD = "W3"
FROZEN_PROTOCOL = "v0.4.6"
FROZEN_PATH = Path(__file__).parents[2] / "recipes" / "familiarity" / "w3_frozen.json"
# The sha256 of the frozen file, as recorded in the v0.4.6 amendment.
FROZEN_SHA256: str | None = "83fff291692f65c55280200ca61c970f1a6656f392b2059464371573228de04e"
REPETITION_RATES = (0.10, 0.30, "natural")


def _decision(picked: dict) -> dict:
    """What one configuration does on the test stream: its selected threshold, or route nothing."""
    safe = picked["n_eligible_routing"]
    return {"selected": picked["selected"] or "route_nothing", "safe_routing_candidates": safe}


def build(fit: dict, select: dict, timings: dict, input_sha256: dict[str, str]) -> dict:
    """Every choice the test run needs, taken from the calibration outputs."""
    return {
        "workload": WORKLOAD,
        "protocol": FROZEN_PROTOCOL,
        "models": {"weights_sha256": WEIGHTS_SHA256},
        "inputs_sha256": {"splits_file": SPLITS_FILE_SHA256, **input_sha256},
        "test_stream": {
            "seeds": list(SEEDS),
            "repetition_rates": list(REPETITION_RATES),
            "store_sizes": ["all" if n is None else n for n in W3_STORE_SIZES],
            "layers": list(W3_LAYERS),
        },
        "system": {key: _decision(cell) for key, cell in select["system"].items()},
        "B2": {key: _decision(c) for key, c in select["B2"].items()},
        "B3": {"temperature": fit["b3"]["temperature"], **_decision(select["B3"])},
        "B3b": {key: _decision(c) for key, c in select["B3b"].items()},
        "best_baseline": select["best_baseline"],
        "slices": select["slices"],
        "simulated_cost_median_ms": timings["median_ms"],
    }


def require_frozen(
    reference_dir: str | Path,
    light_dir: str | Path,
    config_path: str | Path = FROZEN_PATH,
    expected_sha256: str | None = None,
) -> dict:
    """Return the frozen configuration, or refuse. Nothing may read the test stream before this."""
    expected = expected_sha256 or FROZEN_SHA256
    if expected is None:
        raise RuntimeError("no frozen configuration is recorded; the test stream stays locked")
    path = Path(config_path)
    if not path.exists():
        raise RuntimeError(f"{path} does not exist; the test stream stays locked")
    got = sha256_file(path)
    if got != expected:
        raise RuntimeError(f"{path} has sha256 {got}, expected {expected}; the test stream stays locked")
    config = json.loads(path.read_text())
    for role, model_dir in (("reference", reference_dir), ("light", light_dir)):
        weights = sha256_file(Path(model_dir) / "model.safetensors")
        if weights != config["models"]["weights_sha256"][role]:
            raise RuntimeError(f"the {role} weights do not match the manifest; the test stream stays locked")
    return config
