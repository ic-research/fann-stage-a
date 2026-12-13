"""Fine-tune the two W3 models for FANN stage A, then run the pre-test checks.

The rules are in the frozen protocol v0.4.2 (ic-research/fann-stage-a):
protocol/04-models.md gives the recipe and the checks, protocol/06-data.md gives the splits.

Only the official train set is ever downloaded here. The BANKING77 test set is the test stream,
and this module has no path to it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

# Pinned so the row order, and so the splits, cannot move. The row order matches Hugging Face
# PolyAI/banking77 (train split), which the protocol names as the source.
TRAIN_CSV_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/train.csv"
)
TRAIN_CSV_SHA256 = "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"
TRAIN_ROWS = 10_003
NUM_LABELS = 77

SPLIT_SEED = 20261030
SPLIT_SIZES = {"model_training": 5_000, "fit": 2_500, "risk_control": 2_503}

ALPHA = 0.01
QUALITY_BAR = 0.85


@dataclass(frozen=True)
class Recipe:
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    batch_size: int = 32
    epochs: int = 10
    max_length: int = 64
    seed: int = 20261030


@dataclass(frozen=True)
class BaseModel:
    repo: str
    revision: str


RECIPE = Recipe()
MODELS = {
    "reference": BaseModel("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594"),
    "light": BaseModel("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_train_csv(path: str | Path) -> Path:
    """Fetch the train CSV once and refuse a file that is not the pinned one."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TRAIN_CSV_URL, path)
    got = sha256_file(path)
    if got != TRAIN_CSV_SHA256:
        raise ValueError(f"{path} has sha256 {got}, expected {TRAIN_CSV_SHA256}")
    return path


def load_rows(path: str | Path) -> list[tuple[str, str]]:
    """Return (text, intent name) in file order."""
    with open(path, newline="") as f:
        rows = [(row["text"], row["category"]) for row in csv.DictReader(f)]
    if len(rows) != TRAIN_ROWS:
        raise ValueError(f"expected {TRAIN_ROWS} rows, got {len(rows)}")
    return rows


def split_indices() -> dict[str, list[int]]:
    """The protocol's shuffle, cut into model-training, fit, and risk-control splits."""
    import numpy as np

    order = np.random.default_rng(SPLIT_SEED).permutation(TRAIN_ROWS).tolist()
    splits, start = {}, 0
    for name, size in SPLIT_SIZES.items():
        splits[name] = order[start : start + size]
        start += size
    return splits


def splits_digest(splits: dict[str, list[int]]) -> str:
    return hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()


def write_splits(path: str | Path) -> str:
    """Write the split indices to a file, as protocol 06-data.md requires before any model output.

    The file is written once. A later call checks that the file still holds the same indices and
    never rewrites it. Returns the sha256 of the file.
    """
    path = Path(path)
    splits = split_indices()
    payload = json.dumps(
        {"seed": SPLIT_SEED, "sizes": SPLIT_SIZES, "splits": splits, "digest": splits_digest(splits)},
        indent=2,
    )
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(f"{path} does not match the protocol's split; do not overwrite it")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload)
    return sha256_file(path)


def intent_names(rows: list[tuple[str, str]]) -> list[str]:
    """Both label maps come from this one sorted list, so labels compare by name."""
    names = sorted({label for _, label in rows})
    if len(names) != NUM_LABELS:
        raise ValueError(f"expected {NUM_LABELS} intent names, got {len(names)}")
    return names


def fine_tune(
    role: str,
    rows: list[tuple[str, str]],
    out_dir: str | Path,
    recipe: Recipe = RECIPE,
    limit: int | None = None,
) -> dict:
    """Fine-tune one model once. ``limit`` is for a smoke run and cuts data and epochs."""
    import importlib.metadata

    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    out_dir = Path(out_dir)
    if (out_dir / "manifest.json").exists():
        raise FileExistsError(
            f"{out_dir} is already fine-tuned; the protocol allows one run. "
            "Do not delete it or train again. If the other model is missing, stop and ask."
        )

    base = MODELS[role]
    names = intent_names(rows)
    label2id = {name: i for i, name in enumerate(names)}
    id2label = dict(enumerate(names))
    splits = split_indices()
    train = [rows[i] for i in splits["model_training"]]
    epochs = recipe.epochs
    if limit is not None:
        train, epochs = train[:limit], 1

    torch.manual_seed(recipe.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(base.repo, revision=base.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        base.repo,
        revision=base.revision,
        num_labels=NUM_LABELS,
        id2label=id2label,
        label2id=label2id,
        use_safetensors=True,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay
    )
    steps_per_epoch = -(-len(train) // recipe.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, steps_per_epoch * epochs)
    generator = torch.Generator().manual_seed(recipe.seed)

    losses, started = [], time.time()
    model.train()
    for epoch in range(epochs):
        order = torch.randperm(len(train), generator=generator).tolist()
        total = 0.0
        for i in range(0, len(order), recipe.batch_size):
            batch = [train[j] for j in order[i : i + recipe.batch_size]]
            inputs = tokenizer(
                [text for text, _ in batch],
                padding=True,
                truncation=True,
                max_length=recipe.max_length,
                return_tensors="pt",
            ).to(device)
            labels = torch.tensor([label2id[label] for _, label in batch], device=device)
            loss = model(**inputs, labels=labels).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(batch)
        losses.append(round(total / len(train), 4))
        print(f"{role} epoch {epoch + 1}/{epochs} loss {losses[-1]}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    manifest = {
        "protocol": "v0.4.2",
        "role": role,
        "base": asdict(base),
        "recipe": asdict(recipe),
        "train_csv_sha256": TRAIN_CSV_SHA256,
        "splits_sha256": splits_digest(splits),
        "train_rows": len(train),
        "epochs": epochs,
        "smoke": limit is not None,
        "epoch_losses": losses,
        "weights_sha256": sha256_file(out_dir / "model.safetensors"),
        "seconds": round(time.time() - started, 1),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy")},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def predict(model_dir: str | Path, texts: list[str], recipe: Recipe = RECIPE) -> list[str]:
    """Return the top label name for each text."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    id2label = model.config.id2label

    out: list[str] = []
    with torch.inference_mode():
        for i in range(0, len(texts), recipe.batch_size):
            inputs = tokenizer(
                texts[i : i + recipe.batch_size],
                padding=True,
                truncation=True,
                max_length=recipe.max_length,
                return_tensors="pt",
            ).to(device)
            out.extend(id2label[j] for j in model(**inputs).logits.argmax(-1).tolist())
    return out


def upper_bound(errors: int, n: int, delta: float) -> float:
    """One-sided Clopper-Pearson upper bound on a rate, at significance ``delta``."""
    from scipy.stats import beta

    if n == 0 or errors >= n:
        return 1.0
    return float(beta.ppf(1 - delta, errors + 1, n - errors))


def check_models(rows: list[tuple[str, str]], reference_dir: str | Path, light_dir: str | Path) -> dict:
    """Run the protocol's two pre-test checks on the risk-control split."""
    risk = [rows[i] for i in split_indices()["risk_control"]]
    texts = [text for text, _ in risk]
    gold = [label for _, label in risk]

    reference = predict(reference_dir, texts)
    light = predict(light_dir, texts)

    n = len(risk)
    accuracy = sum(a == b for a, b in zip(reference, gold)) / n
    disagreements = sum(a != b for a, b in zip(light, reference))
    bound = upper_bound(disagreements, n, 0.05)
    return {
        "n_risk_control": n,
        "reference_accuracy": round(accuracy, 4),
        "light_accuracy": round(sum(a == b for a, b in zip(light, gold)) / n, 4),
        "quality_bar": QUALITY_BAR,
        "quality_bar_passed": accuracy >= QUALITY_BAR,
        "disagreements": disagreements,
        "disagreement_rate": round(disagreements / n, 4),
        "upper_bound": round(bound, 4),
        "alpha": ALPHA,
        # A light path whose bound is within alpha leaves the gate nothing to decide.
        "light_path_too_strong": bound <= ALPHA,
    }
