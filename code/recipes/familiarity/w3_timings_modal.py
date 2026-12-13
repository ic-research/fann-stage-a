"""W3 part timings on a Modal A10G, for the simulated cost (protocol 07).

From the quotient repo:

    uv run --with modal modal run recipes/familiarity/w3_timings_modal.py --smoke
    uv run --with modal modal run recipes/familiarity/w3_timings_modal.py

Times 500 fit-split queries one at a time and writes ``w3/timings/timings.json`` on the
``fann-stage-a`` Volume. The smoke run times 20 and writes nothing.
"""

from __future__ import annotations

import json

import modal

APP_NAME = "fann-stage-a-w3-timings"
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
def run(smoke: bool = False) -> dict:
    import importlib.metadata
    from pathlib import Path

    import torch

    from quotient.familiarity import w3_cache as wc
    from quotient.familiarity import w3_timings as wt
    from quotient.finetune.banking77 import download_train_csv, load_rows

    root = Path(CACHE_MOUNT) / "w3"
    out = root / "timings" / "timings.json"
    if out.exists() and not smoke:
        raise FileExistsError(f"{out} exists; the timings are measured once")

    rows = load_rows(download_train_csv(root / "train.csv"))
    splits = wc.load_splits(root / "splits.json")
    weights = {role: wc.check_weights(root / "final" / role, role) for role in ("reference", "light")}
    n = 20 if smoke else wt.N_TIMED
    texts = [rows[i][0] for i in splits["fit"][: wt.WARMUP + n]]

    result = wt.measure(texts, root / "final" / "reference", root / "final" / "light", "cuda", n)
    result.update(
        {
            "smoke": smoke,
            "label": "simulated cost",
            "weights_sha256": weights,
            "device": torch.cuda.get_device_name(0),
            "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")},
        }
    )
    if not smoke:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        volume.commit()
    return result


@app.local_entrypoint()
def main(smoke: bool = False) -> None:
    result = run.remote(smoke)
    print(json.dumps(result, indent=2))
    if not smoke:
        from pathlib import Path

        local = Path("runs/familiarity/w3/timings.json")
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps(result, indent=2))
