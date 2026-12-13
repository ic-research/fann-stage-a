"""W3 test run, CPU half: apply the frozen configuration to the cached test outputs.

From the quotient repo, after the Modal run:

    uv run --with modal modal volume get fann-stage-a w3/test/test_cache.npz runs/familiarity/w3/test/
    uv run --with modal modal volume get fann-stage-a w3/test/manifest.json runs/familiarity/w3/test/
    uv run python recipes/familiarity/w3_test_eval.py

Writes ``recipes/familiarity/w3_results/``: the raw table of every run, the streams and the gate
verdicts.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from quotient.familiarity import w3_test
from quotient.familiarity.w3_cache import sha256_file

RUN_DIR = Path("runs/familiarity/w3/test")
OUT_DIR = Path("recipes/familiarity/w3_results")


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"{OUT_DIR} exists; the test results are computed once")
    cache = RUN_DIR / "test_cache.npz"
    manifest = json.loads((RUN_DIR / "manifest.json").read_text())
    config = w3_test.require_frozen_cache(manifest, cache)
    with np.load(cache) as data:
        arrays = {name: data[name] for name in data.files}

    table, streams = w3_test.run_all(arrays, config)
    verdicts = w3_test.verdicts(table, config)

    OUT_DIR.mkdir(parents=True)
    fields = list(dict.fromkeys(key for row in table for key in row))
    with open(OUT_DIR / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    summary = {
        "manifest": manifest,
        "streams": streams,
        "verdicts": verdicts,
        "runs_csv_sha256": sha256_file(OUT_DIR / "runs.csv"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {len(table)} rows to {OUT_DIR}")


if __name__ == "__main__":
    main()
