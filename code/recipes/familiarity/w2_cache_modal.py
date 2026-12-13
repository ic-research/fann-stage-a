"""W2 quick check: run SpeciesNet once on the CCT-20 fit split, and time its parts.

From the quotient repo:

    uv run --with modal modal run recipes/familiarity/w2_cache_modal.py --smoke
    uv run --with modal modal run recipes/familiarity/w2_cache_modal.py

Only fit-split images are unpacked. Writes ``w2/check/fit_cache.npz`` and ``w2/check/manifest.json``
to the ``fann-stage-a`` Volume. The smoke run writes nothing.
"""

from __future__ import annotations

import json

import modal

APP_NAME = "fann-stage-a-w2-check"
VOLUME_NAME = "fann-stage-a"
CACHE_MOUNT = "/cache"
SPLITS_SHA256 = "3d39a2c12ee1f11a0ca724d959a123f6a85a62f111492f9c25b667d9af002a7b"
# Protocol 04: the blocks at 25%, 50%, and 75% of the block count, rounded down.
DEPTH_SHARES = (0.25, 0.50, 0.75)
BATCH_SIZE = 32
TIMING_IMAGES = 300

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("speciesnet==5.0.6")
    .add_local_python_source("quotient")
)


@app.function(
    image=image, gpu="A10G", cpu=8, memory=32768, timeout=2 * 60 * 60, volumes={CACHE_MOUNT: volume}
)
def run(smoke: bool) -> dict:
    import hashlib
    import re
    import tarfile
    import time
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    import torch
    from speciesnet.classifier import SpeciesNetClassifier
    from speciesnet.utils import load_rgb_image

    from quotient.familiarity import w2_data

    root = Path(CACHE_MOUNT) / "w2"
    out_dir = root / "check"
    if out_dir.exists() and not smoke:
        raise RuntimeError(f"{out_dir} exists; delete it by hand to run again")

    split_text = (root / "splits.json").read_bytes()
    if hashlib.sha256(split_text).hexdigest() != SPLITS_SHA256:
        raise RuntimeError("splits.json is not the declared split")
    fit_ids = json.loads(split_text)["splits"]["fit"]
    if smoke:
        fit_ids = fit_ids[:64]
    by_id = {im["id"]: im for im in w2_data.load_images(root / "annotations")}
    wanted = {by_id[i]["file_name"]: i for i in fit_ids}

    local = Path("/tmp/fit")
    local.mkdir()
    found: dict[str, Path] = {}
    with tarfile.open(root / "raw" / "eccv_18_all_images_sm.tar.gz", "r|gz") as tar:
        for member in tar:
            name = member.name.rsplit("/", 1)[-1]
            if member.isfile() and name in wanted:
                (local / name).write_bytes(tar.extractfile(member).read())
                found[wanted[name]] = local / name
                if len(found) == len(wanted):
                    break
    missing = [i for i in fit_ids if i not in found]
    if missing:
        raise RuntimeError(f"{len(missing)} fit images are not in the archive")
    print(f"unpacked {len(found)} fit images")

    weights = next((root / "speciesnet").glob("*.pt"))
    labels = next((root / "speciesnet").glob("*.labels.*.txt")).read_text().splitlines()
    model = torch.load(weights, map_location="cuda", weights_only=False).eval()

    # The output of a block is the last graph node that belongs to it.
    last_node: dict[str, str] = {}
    for node in model.graph.nodes:
        match = re.search(r"/(block\d+[a-z]+)_", str(node.target))
        if node.op == "call_module" and match:
            last_node[match.group(1)] = str(node.target)
    blocks = list(last_node)
    depths = [int(share * len(blocks)) for share in DEPTH_SHARES]
    taps = {k: last_node[blocks[k - 1]] for k in depths}
    print("blocks", len(blocks), "depths", depths, [blocks[k - 1] for k in depths])

    grabbed: dict[int, torch.Tensor] = {}
    modules = dict(model.named_modules())
    handles = [
        modules[target].register_forward_hook(lambda _m, _i, output, k=k: grabbed.__setitem__(k, output))
        for k, target in taps.items()
    ]

    stub = SimpleNamespace(model_info=SimpleNamespace(type_="full_image"))

    class Images(torch.utils.data.Dataset):
        def __len__(self):
            return len(fit_ids)

        def __getitem__(self, i):
            img = load_rgb_image(str(found[fit_ids[i]]))
            if img is None:
                raise RuntimeError(f"cannot read {fit_ids[i]}")
            arr = SpeciesNetClassifier.preprocess(stub, img)[0].arr
            return torch.from_numpy(arr.astype(np.float32) / 255)

    loader = torch.utils.data.DataLoader(Images(), batch_size=BATCH_SIZE, num_workers=8)

    def signature(feature_map):
        pooled = feature_map.mean(dim=(2, 3))
        return torch.nn.functional.normalize(pooled, dim=1)

    top1, top1_prob, signatures = [], [], {k: [] for k in depths}
    timing_batch = []
    with torch.inference_mode():
        for batch in loader:
            if len(timing_batch) < TIMING_IMAGES:
                timing_batch.extend(batch[: TIMING_IMAGES - len(timing_batch)])
            logits = model(batch.cuda())
            prob, label = torch.softmax(logits, dim=1).max(dim=1)
            top1.append(label.cpu().numpy())
            top1_prob.append(prob.cpu().numpy())
            for k in depths:
                if not signatures[k]:
                    print("depth", k, "feature map", tuple(grabbed[k].shape))
                signatures[k].append(signature(grabbed[k]).cpu().numpy())
    for handle in handles:
        handle.remove()

    # Timings, one image at a time, in milliseconds (median).
    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    timings = {}
    with torch.inference_mode():
        inputs = [x[None].cuda() for x in timing_batch]
        for x in inputs[:20]:
            model(x)
        full = []
        for x in inputs:
            start = now()
            model(x)
            full.append(now() - start)
        timings["full"] = float(np.median(full) * 1000)
        for k, target in taps.items():
            mark: dict = {}

            def stamp(_m, _i, output):
                mark["time"], mark["map"] = now(), output

            handle = modules[target].register_forward_hook(stamp)
            prefix, sig = [], []
            for x in inputs:
                start = now()
                model(x)
                prefix.append(mark["time"] - start)
                start = now()
                signature(mark["map"]).cpu()
                sig.append(now() - start)
            handle.remove()
            timings[f"prefix_{k}"] = float(np.median(prefix) * 1000)
            timings[f"signature_{k}"] = float(np.median(sig) * 1000)

    summary = {
        "n": len(fit_ids),
        "smoke": smoke,
        "depths": depths,
        "blocks": [blocks[k - 1] for k in depths],
        "block_count": len(blocks),
        "timings_ms": timings,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "splits_sha256": SPLITS_SHA256,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    top1 = np.concatenate(top1)
    names = [labels[i].split(";")[-1] for i in top1]
    if smoke:
        summary["sample"] = [[by_id[i]["categories"], names[j]] for j, i in enumerate(fit_ids[:16])]
        return summary

    out_dir.mkdir()
    np.savez(
        out_dir / "fit_cache.npz",
        ids=np.array(fit_ids),
        top1=top1,
        top1_prob=np.concatenate(top1_prob),
        top1_name=np.array(names),
        **{f"sig_{k}": np.concatenate(signatures[k]) for k in depths},
    )
    summary["cache_sha256"] = hashlib.sha256((out_dir / "fit_cache.npz").read_bytes()).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


@app.local_entrypoint()
def main(smoke: bool = False) -> None:
    print(json.dumps(run.remote(smoke), indent=2))
