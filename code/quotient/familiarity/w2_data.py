"""W2, CCT-20: the images and the burst split (protocol 06).

Whole bursts are assigned at random with seed ``20261030``: 25% fit, 25% risk-control, 50% test.
A burst is the dataset's sequence id. Inside a split, images are in capture-time order, then by id.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from quotient.familiarity.config import MASTER_SEED

SPLIT_SHARES = (("fit", 0.25), ("risk_control", 0.25), ("test", 0.50))


def load_images(annotation_dir: str | Path) -> list[dict]:
    """Every CCT-20 image from the five benchmark annotation files, with its category names."""
    images: dict[str, dict] = {}
    files = sorted(Path(annotation_dir).rglob("*_annotations.json"))
    if len(files) != 5:
        raise ValueError(f"expected the 5 benchmark annotation files, found {len(files)}")
    for path in files:
        data = json.loads(path.read_text())
        names = {c["id"]: c["name"] for c in data["categories"]}
        labels: dict[str, set[str]] = {}
        for a in data["annotations"]:
            labels.setdefault(a["image_id"], set()).add(names[a["category_id"]])
        for im in data["images"]:
            if im["id"] in images:
                raise ValueError(f"image {im['id']} is in two annotation files")
            images[im["id"]] = {
                "id": im["id"],
                "file_name": im["file_name"],
                "seq_id": im["seq_id"],
                "date_captured": str(im["date_captured"]),
                "location": im["location"],
                "categories": sorted(labels.get(im["id"], set())),
            }
    return [images[k] for k in sorted(images)]


def burst_splits(images: list[dict], seed: int = MASTER_SEED) -> dict[str, list[str]]:
    """Image ids of each split. All images of one burst go to one split."""
    bursts = sorted({im["seq_id"] for im in images})
    order = np.random.default_rng(seed).permutation(len(bursts))
    split_of, start = {}, 0
    for i, (name, share) in enumerate(SPLIT_SHARES):
        last = i == len(SPLIT_SHARES) - 1
        end = len(bursts) if last else start + int(round(share * len(bursts)))
        for j in order[start:end]:
            split_of[bursts[j]] = name
        start = end
    out: dict[str, list[str]] = {name: [] for name, _ in SPLIT_SHARES}
    for im in sorted(images, key=lambda im: (im["date_captured"], im["id"])):
        out[split_of[im["seq_id"]]].append(im["id"])
    return out


def write_splits(path: str | Path, images: list[dict]) -> str:
    """Write the split file once, and return its sha256. A different existing file is an error."""
    text = json.dumps({"seed": MASTER_SEED, "splits": burst_splits(images)}, indent=1)
    path = Path(path)
    if path.exists() and path.read_text() != text:
        raise ValueError(f"{path} holds a different split")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()
