"""Fine-tune the two W3 models for FANN stage A on a Modal GPU, launched from this machine.

The protocol allows one fine-tuning run. Do a smoke run first: it writes to a separate folder
and proves the image and the loop work.

From the quotient repo:

    uv run --with modal modal run recipes/finetune/banking77/finetune_modal.py --smoke
    uv run --with modal modal run recipes/finetune/banking77/finetune_modal.py

The final run stops if it finds an earlier final run on the Volume. Results stay on the
``fann-stage-a`` Volume, and the manifests and checks print here.
"""

from __future__ import annotations

import json

import modal

APP_NAME = "fann-stage-a-w3-finetune"
VOLUME_NAME = "fann-stage-a"
CACHE_MOUNT = "/cache"
TRAIN_CSV = f"{CACHE_MOUNT}/w3/train.csv"

# Exact versions, because the manifests record what produced the weights.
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
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def run_dir(smoke: bool) -> str:
    return f"{CACHE_MOUNT}/w3/{'smoke' if smoke else 'final'}"


@app.function(image=image, gpu="A10G", timeout=60 * 60, volumes={CACHE_MOUNT: volume})
def finetune(role: str, smoke: bool = False) -> dict:
    import shutil
    from pathlib import Path

    from quotient.finetune.banking77 import download_train_csv, fine_tune, load_rows, write_splits

    out_dir = Path(run_dir(smoke)) / role
    if smoke and out_dir.exists():
        shutil.rmtree(out_dir)
    rows = load_rows(download_train_csv(TRAIN_CSV))
    # The split file goes to disk before any model runs, as protocol 06-data.md requires.
    splits_file_sha256 = write_splits(f"{CACHE_MOUNT}/w3/splits.json")
    volume.commit()
    manifest = fine_tune(role, rows, out_dir, limit=64 if smoke else None)
    manifest["splits_file_sha256"] = splits_file_sha256
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    volume.commit()
    return manifest


@app.function(image=image, gpu="A10G", timeout=30 * 60, volumes={CACHE_MOUNT: volume})
def check(smoke: bool = False) -> dict:
    from pathlib import Path

    from quotient.finetune.banking77 import check_models, download_train_csv, load_rows

    volume.reload()
    root = Path(run_dir(smoke))
    rows = load_rows(download_train_csv(TRAIN_CSV))
    report = check_models(rows, root / "reference", root / "light")
    (root / "check.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(smoke: bool = False) -> None:
    for role in ("reference", "light"):
        print(json.dumps(finetune.remote(role, smoke), indent=2))
    print(json.dumps(check.remote(smoke), indent=2))
