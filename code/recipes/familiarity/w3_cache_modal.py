"""W3 calibration phase 2 on a Modal GPU: cache one record per calibration query.

Reads the train CSV, the split file and the two fine-tuned models from the ``fann-stage-a`` Volume,
checks their hashes, and writes ``w3/cache/calibration.npz`` with a manifest. The fit split and the
risk-control split only: nothing here can read the test stream.

From the quotient repo:

    uv run --with modal modal run recipes/familiarity/w3_cache_modal.py --smoke
    uv run --with modal modal run recipes/familiarity/w3_cache_modal.py

The smoke run keeps 64 queries of each split and writes to ``w3/cache-smoke``. The full run refuses
to overwrite an existing cache.
"""

from __future__ import annotations

import json

import modal

APP_NAME = "fann-stage-a-w3-cache"
VOLUME_NAME = "fann-stage-a"
CACHE_MOUNT = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.48.3",
        "numpy==1.26.4",
        "scipy==1.13.1",
        "safetensors==0.5.3",
    )
    .env({"HF_HOME": f"{CACHE_MOUNT}/huggingface"})
    .add_local_python_source("quotient")
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)


@app.function(image=image, gpu="A10G", timeout=60 * 60, volumes={CACHE_MOUNT: volume})
def build(smoke: bool = False) -> dict:
    import importlib.metadata
    import shutil
    import time
    from pathlib import Path

    import numpy as np
    import torch

    from quotient.familiarity import w3_cache as wc
    from quotient.finetune.banking77 import TRAIN_CSV_SHA256, download_train_csv, load_rows

    root = Path(CACHE_MOUNT) / "w3"
    out_dir = root / ("cache-smoke" if smoke else "cache")
    if out_dir.exists():
        if not smoke:
            raise FileExistsError(f"{out_dir} exists; the calibration cache is built once")
        shutil.rmtree(out_dir)

    started = time.time()
    torch.manual_seed(0)
    rows = load_rows(download_train_csv(root / "train.csv"))
    splits = wc.load_splits(root / "splits.json")
    weights = {role: wc.check_weights(root / "final" / role, role) for role in ("reference", "light")}

    arrays, manifest = wc.build_cache(
        rows,
        splits,
        root / "final" / "reference",
        root / "final" / "light",
        device="cuda",
        limit=64 if smoke else None,
    )
    check = wc.risk_control_check(arrays)

    out_dir.mkdir(parents=True)
    np.savez(out_dir / "calibration.npz", **arrays)
    manifest.update(
        {
            "smoke": smoke,
            "inputs": {
                "train_csv_sha256": TRAIN_CSV_SHA256,
                "splits_file_sha256": wc.SPLITS_FILE_SHA256,
                "weights_sha256": weights,
            },
            "calibration_npz_sha256": wc.sha256_file(out_dir / "calibration.npz"),
            "risk_control_check": check,
            "matches_v043": None if smoke else check == wc.EXPECTED_V043,
            "seconds": round(time.time() - started, 1),
            "device": torch.cuda.get_device_name(0),
            "versions": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "numpy")},
        }
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    volume.commit()
    return manifest


@app.local_entrypoint()
def main(smoke: bool = False) -> None:
    manifest = build.remote(smoke)
    manifest.pop("label_names", None)
    print(json.dumps(manifest, indent=2))
