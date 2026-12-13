"""W3 calibration phase 6: write the frozen configuration from the calibration outputs.

From the quotient repo:

    uv run python recipes/familiarity/w3_freeze.py

Writes ``recipes/familiarity/w3_frozen.json`` and prints its sha256. Refuses to overwrite it.
"""

from __future__ import annotations

import json
from pathlib import Path

from quotient.familiarity import w3_frozen
from quotient.familiarity.w3_cache import sha256_file

RUN_DIR = Path("runs/familiarity/w3")


def main() -> None:
    out = w3_frozen.FROZEN_PATH
    if out.exists():
        raise FileExistsError(f"{out} exists; the configuration is frozen once")
    files = {
        "calibration_npz": RUN_DIR / "calibration.npz",
        "fit_json": RUN_DIR / "fit.json",
        "b3b_weights": RUN_DIR / "b3b_weights.npz",
        "timings_json": RUN_DIR / "timings.json",
        "select_json": RUN_DIR / "select.json",
    }
    hashes = {name: sha256_file(path) for name, path in files.items()}
    fit, select, timings = (
        json.loads(files[n].read_text()) for n in ("fit_json", "select_json", "timings_json")
    )
    # The selection must come from exactly these inputs.
    for name in ("calibration_npz", "fit_json", "b3b_weights", "timings_json"):
        if select["inputs"][f"{name}_sha256"] != hashes[name]:
            raise ValueError(f"select.json was not computed from this {files[name]}")

    config = w3_frozen.build(fit, select, timings, hashes)
    out.write_text(json.dumps(config, indent=2) + "\n")
    print(f"wrote {out}\nsha256 {sha256_file(out)}")


if __name__ == "__main__":
    main()
