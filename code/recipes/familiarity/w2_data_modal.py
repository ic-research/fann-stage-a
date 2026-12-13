"""W2 data and reference model, downloaded once to the ``fann-stage-a`` Volume.

From the quotient repo:

    uv run --with modal modal run recipes/familiarity/w2_data_modal.py

Fetches the CCT-20 benchmark images and annotations from LILA BC (CDLA-Permissive 1.0) and the
SpeciesNet v4.0.3b whole-image classifier from Kaggle (Apache-2.0), and records the sha256 of each
file. Files already on the Volume are not fetched again.
"""

from __future__ import annotations

import json

import modal

APP_NAME = "fann-stage-a-w2-data"
VOLUME_NAME = "fann-stage-a"
CACHE_MOUNT = "/cache"
LILA = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps"
FILES = {
    "eccv_18_annotations.tar.gz": f"{LILA}/eccv_18_annotations.tar.gz",
    "eccv_18_all_images_sm.tar.gz": f"{LILA}/eccv_18_all_images_sm.tar.gz",
    "speciesnet_v4.0.3b.tar.gz": (
        "https://www.kaggle.com/api/v1/models/google/speciesnet/pyTorch/v4.0.3b/1/download"
    ),
}

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)
image = modal.Image.debian_slim(python_version="3.12")


@app.function(image=image, timeout=2 * 60 * 60, volumes={CACHE_MOUNT: volume})
def fetch() -> dict:
    import hashlib
    import shutil
    import tarfile
    import urllib.request
    from pathlib import Path

    raw = Path(CACHE_MOUNT) / "w2" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, url in FILES.items():
        path = raw / name
        if not path.exists():
            partial = Path("/tmp") / name
            try:
                with urllib.request.urlopen(url) as response, open(partial, "wb") as f:
                    shutil.copyfileobj(response, f, 1 << 22)
            except urllib.error.HTTPError as err:
                summary[name] = {"error": f"HTTP {err.code} {err.reason}"}
                continue
            shutil.move(partial, path)
            volume.commit()
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                digest.update(chunk)
        summary[name] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}

    annotations = Path(CACHE_MOUNT) / "w2" / "annotations"
    if not annotations.exists():
        with tarfile.open(raw / "eccv_18_annotations.tar.gz") as tar:
            tar.extractall(annotations, filter="data")
    model = Path(CACHE_MOUNT) / "w2" / "speciesnet"
    if (raw / "speciesnet_v4.0.3b.tar.gz").exists() and not model.exists():
        with tarfile.open(raw / "speciesnet_v4.0.3b.tar.gz") as tar:
            tar.extractall(model, filter="data")
    (Path(CACHE_MOUNT) / "w2" / "downloads.json").write_text(json.dumps(summary, indent=2))
    volume.commit()

    summary["annotation_files"] = {
        str(p.relative_to(annotations)): p.stat().st_size for p in sorted(annotations.rglob("*.json"))
    }
    if model.exists():
        summary["model_files"] = {
            str(p.relative_to(model)): p.stat().st_size for p in sorted(model.rglob("*")) if p.is_file()
        }
    return summary


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(fetch.remote(), indent=2))
