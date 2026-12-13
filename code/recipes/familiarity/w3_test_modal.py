"""W3 test run, GPU half: cache both models' outputs on the official test queries, once.

From the quotient repo:

    uv run --with modal modal run recipes/familiarity/w3_test_modal.py --smoke
    uv run --with modal modal run recipes/familiarity/w3_test_modal.py

The guard runs first: the frozen configuration and both model hashes must match. The smoke run
uses 64 fit-split queries, so it never opens the test file, and writes nothing. The full run writes
``w3/test/`` on the ``fann-stage-a`` Volume and refuses to overwrite it.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "fann-stage-a-w3-test"
VOLUME_NAME = "fann-stage-a"
CACHE_MOUNT = "/cache"
FROZEN_IN_IMAGE = "/root/w3_frozen.json"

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
    .add_local_file(Path(__file__).parent / "w3_frozen.json", FROZEN_IN_IMAGE)
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)


@app.function(image=image, gpu="A10G", timeout=60 * 60, volumes={CACHE_MOUNT: volume})
def run(smoke: bool = False) -> dict:
    import importlib.metadata

    import numpy as np
    import torch

    from quotient.familiarity import w3_cache as wc
    from quotient.familiarity import w3_frozen, w3_test
    from quotient.finetune.banking77 import download_train_csv, load_rows

    root = Path(CACHE_MOUNT) / "w3"
    out_dir = root / "test"
    if out_dir.exists() and not smoke:
        raise FileExistsError(f"{out_dir} exists; the test stream is read once")
    reference, light = root / "final" / "reference", root / "final" / "light"
    config = w3_frozen.require_frozen(reference, light, FROZEN_IN_IMAGE)

    if smoke:
        train = load_rows(download_train_csv(root / "train.csv"))
        rows = [train[i] for i in wc.load_splits(root / "splits.json")["fit"][:64]]
    else:
        rows = w3_test.read_test_rows(config, out_dir / "test.csv")

    torch.manual_seed(0)
    arrays = w3_test.build_cache(rows, reference, light, device="cuda")
    summary = {
        "smoke": smoke,
        "n": len(rows),
        "frozen_sha256": w3_frozen.FROZEN_SHA256,
        "weights_sha256": config["models"]["weights_sha256"],
        "device": torch.cuda.get_device_name(0),
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")},
    }
    if not smoke:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "test_cache.npz", **arrays)
        summary["test_csv_sha256"] = wc.sha256_file(out_dir / "test.csv")
        summary["cache_sha256"] = wc.sha256_file(out_dir / "test_cache.npz")
        (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2))
        volume.commit()
    return summary


@app.local_entrypoint()
def main(smoke: bool = False) -> None:
    print(json.dumps(run.remote(smoke), indent=2))
