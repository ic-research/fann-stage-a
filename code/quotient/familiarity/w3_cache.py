"""Calibration phase 2 for W3: cache one record per calibration query, once.

Every later calibration step (temperature, B3b, quantiles, replay, risk control) runs on CPU from
this cache. The cache holds the fit split and the risk-control split only. This module reads only
the official train CSV, by the row indices in the split file, so it has no path to the test stream.

Rules: protocol 04 (gate depths, signature), 05 (B2 embedding), 06 (splits, slice embedding).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from quotient.familiarity.config import PROTOCOL_VERSION, W3_LAYERS

# Recorded in the protocol amendments. A mismatch stops the run before any model output exists.
SPLITS_FILE_SHA256 = "ea495d9381442365c4f43ce347f8ab14fb37005c681b324956d9f33f134b4b0c"  # v0.4.3
WEIGHTS_SHA256 = {  # v0.4.3, model.safetensors
    "reference": "4b97d363ba36242a37474cc19ca9adfef355c989a51489000a0e42182e603501",
    "light": "8d3966629d225d0564853ff45d21c5d7596fe9570989a3a7053250e8bd856e67",
}

# Protocol 06 (slice) and 05 (B2): fixed embeddings, pinned, mean pool, L2-normalized.
SLICE_EMBEDDING = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", 256)
B2_EMBEDDING = ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130", 384)

MAX_LENGTH = 64  # the W3 recipe's maximum length; the models were trained and checked with it
BATCH_SIZE = 32  # the batch size of the fine-tuning check, so padding matches the v0.4.3 numbers
CALIBRATION_SPLITS = ("fit", "risk_control")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_splits(path: str | Path) -> dict[str, list[int]]:
    """Read the split file written before fine-tuning, and refuse any other file."""
    got = sha256_file(path)
    if got != SPLITS_FILE_SHA256:
        raise ValueError(f"{path} has sha256 {got}, expected {SPLITS_FILE_SHA256}")
    return json.loads(Path(path).read_text())["splits"]


def check_weights(model_dir: str | Path, role: str) -> str:
    got = sha256_file(Path(model_dir) / "model.safetensors")
    if got != WEIGHTS_SHA256[role]:
        raise ValueError(f"{role} weights have sha256 {got}, expected {WEIGHTS_SHA256[role]}")
    return got


def calibration_rows(splits: dict[str, list[int]], limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of the fit split then the risk-control split, in split-file order, and a split code.

    The split code is 0 for fit and 1 for risk-control. ``limit`` keeps the first rows of each split,
    for a smoke run. Refuses any overlap with the model-training split.
    """
    training = set(splits["model_training"])
    rows, codes = [], []
    for code, name in enumerate(CALIBRATION_SPLITS):
        part = splits[name] if limit is None else splits[name][:limit]
        if training.intersection(part):
            raise ValueError(f"the {name} split overlaps the model-training split")
        rows.extend(part)
        codes.extend([code] * len(part))
    if len(set(rows)) != len(rows):
        raise ValueError("the fit and risk-control splits overlap")
    return np.asarray(rows, dtype=np.int64), np.asarray(codes, dtype=np.int8)


def mean_pool(hidden, mask):
    """Mean of the hidden states over the non-padding tokens, then L2-normalized (protocol 04)."""
    import torch

    m = mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    return torch.nn.functional.normalize(pooled, p=2, dim=-1)


def encode_classifier(
    model_dir: str | Path,
    texts: list[str],
    layers: tuple[int, ...] = (),
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Logits of a fine-tuned classifier, and the pooled signature at each requested encoder layer.

    ``hidden_states[0]`` is the embedding output, so ``hidden_states[k]`` is the output of encoder
    layer ``k``. Also returns how many texts the tokenizer truncated at ``MAX_LENGTH``.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    logits, sigs = [], {k: [] for k in layers}
    truncated = 0
    with torch.inference_mode():
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            full = tokenizer(batch, truncation=False)["input_ids"]
            truncated += sum(len(ids) > MAX_LENGTH for ids in full)
            enc = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            enc = enc.to(device)
            out = model(**enc, output_hidden_states=bool(layers))
            logits.append(out.logits.float().cpu())
            for k in layers:
                sigs[k].append(mean_pool(out.hidden_states[k].float(), enc["attention_mask"]).cpu())
    result = {"logits": torch.cat(logits).numpy(), "truncated": np.asarray(truncated)}
    for k in layers:
        result[f"sig_l{k}"] = torch.cat(sigs[k]).numpy().astype(np.float32)
    return result


def embed(repo: str, revision: str, max_length: int, texts: list[str], device: str = "cpu") -> np.ndarray:
    """Sentence embedding with a pinned model: mean pool over non-padding tokens, L2-normalized."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModel.from_pretrained(repo, revision=revision, use_safetensors=True).to(device).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), BATCH_SIZE):
            enc = tokenizer(
                texts[i : i + BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            hidden = model(**enc).last_hidden_state.float()
            out.append(mean_pool(hidden, enc["attention_mask"]).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def label_names(model_dir: str | Path) -> list[str]:
    config = json.loads((Path(model_dir) / "config.json").read_text())
    id2label = {int(k): v for k, v in config["id2label"].items()}
    return [id2label[i] for i in range(len(id2label))]


def build_cache(
    rows: list[tuple[str, str]],
    splits: dict[str, list[int]],
    reference_dir: str | Path,
    light_dir: str | Path,
    device: str = "cpu",
    limit: int | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Return the cached arrays and a manifest. Nothing is written here."""
    names = label_names(reference_dir)
    if label_names(light_dir) != names:
        raise ValueError("the two models emit different label names; protocol 04 says stop")
    label_id = {name: i for i, name in enumerate(names)}

    row_index, split_code = calibration_rows(splits, limit)
    texts = [rows[i][0] for i in row_index]
    gold = np.asarray([label_id[rows[i][1]] for i in row_index], dtype=np.int64)

    ref = encode_classifier(reference_dir, texts, W3_LAYERS, device)
    light = encode_classifier(light_dir, texts, (), device)
    ref_logits = ref["logits"].astype(np.float32)
    light_logits = light["logits"].astype(np.float32)

    log_probs = ref_logits - np.logaddexp.reduce(ref_logits, axis=1, keepdims=True)
    arrays = {
        "row_index": row_index,
        "split": split_code,
        "text_sha256": np.asarray([sha256_bytes(t.encode()) for t in texts], dtype="S64"),
        "gold": gold,
        "y_full": ref_logits.argmax(1).astype(np.int64),
        "y_light": light_logits.argmax(1).astype(np.int64),
        "ref_logits": ref_logits,
        "light_logits": light_logits,
        "loss_ref": (-log_probs[np.arange(len(gold)), gold]).astype(np.float32),
        **{f"sig_l{k}": ref[f"sig_l{k}"] for k in W3_LAYERS},
        "slice_emb": embed(*SLICE_EMBEDDING, texts, device),
        "b2_emb": embed(*B2_EMBEDDING, texts, device),
    }
    manifest = {
        "protocol": PROTOCOL_VERSION,
        "phase": "W3 calibration phase 2",
        "splits": {name: int((split_code == c).sum()) for c, name in enumerate(CALIBRATION_SPLITS)},
        "limit": limit,
        "label_names": names,
        "layers": list(W3_LAYERS),
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "truncated_at_max_length": int(ref["truncated"]),
        "slice_embedding": {
            "repo": SLICE_EMBEDDING[0],
            "revision": SLICE_EMBEDDING[1],
            "max_length": SLICE_EMBEDDING[2],
        },
        "b2_embedding": {"repo": B2_EMBEDDING[0], "revision": B2_EMBEDDING[1], "max_length": B2_EMBEDDING[2]},
        "shapes": {k: list(v.shape) for k, v in arrays.items()},
    }
    return arrays, manifest


def risk_control_check(arrays: dict[str, np.ndarray]) -> dict:
    """Recompute the v0.4.3 numbers from the cache: they must match the fine-tuning check."""
    rc = arrays["split"] == 1
    gold, y_full, y_light = arrays["gold"][rc], arrays["y_full"][rc], arrays["y_light"][rc]
    return {
        "n": int(rc.sum()),
        "reference_accuracy": round(float((y_full == gold).mean()), 4),
        "light_accuracy": round(float((y_light == gold).mean()), 4),
        "disagreements": int((y_full != y_light).sum()),
    }


EXPECTED_V043 = {"n": 2503, "reference_accuracy": 0.9033, "light_accuracy": 0.9073, "disagreements": 145}
