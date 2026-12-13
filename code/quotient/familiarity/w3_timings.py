"""Part timings for the W3 simulated cost (protocol 07).

Each part is the wall-clock median at batch size 1 on calibration inputs, after a 10-input warm-up
that is not timed. Tokenization is not timed. A simulated cost does not decide Gate 1.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from quotient.familiarity.config import W3_LAYERS
from quotient.familiarity.policy import Route
from quotient.familiarity.store import HistoryStore
from quotient.familiarity.w3_cache import B2_EMBEDDING, MAX_LENGTH, mean_pool
from quotient.familiarity.w3_fit import _b3b_network

WARMUP = 10
N_TIMED = 500
STORE_SIZES = {"1000": 1_000, "all": 2_503}  # "all" is the whole risk-control stream


def bert_prefix(model, enc, k: int):
    """The reference model up to the output of encoder layer ``k``. One unpadded input."""
    hidden = model.bert.embeddings(input_ids=enc["input_ids"], token_type_ids=enc.get("token_type_ids"))
    for layer in model.bert.encoder.layer[:k]:
        out = layer(hidden)
        hidden = out[0] if isinstance(out, tuple) else out
    return hidden


def bert_rest(model, hidden, k: int):
    """The reference model from layer ``k`` to the logits."""
    for layer in model.bert.encoder.layer[k:]:
        out = layer(hidden)
        hidden = out[0] if isinstance(out, tuple) else out
    return model.classifier(model.dropout(model.bert.pooler(hidden)))


def measure(
    texts: list[str],
    reference_dir: str | Path,
    light_dir: str | Path,
    device: str = "cuda",
    n_timed: int = N_TIMED,
    b2_model: tuple[str, str | None] = B2_EMBEDDING[:2],
) -> dict:
    """Median milliseconds of every part. ``texts`` must hold ``WARMUP + n_timed`` calibration inputs."""
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    if len(texts) < WARMUP + n_timed:
        raise ValueError(f"need {WARMUP + n_timed} inputs, got {len(texts)}")
    ref_tok = AutoTokenizer.from_pretrained(reference_dir)
    light_tok = AutoTokenizer.from_pretrained(light_dir)
    b2_tok = AutoTokenizer.from_pretrained(b2_model[0], revision=b2_model[1])
    reference = AutoModelForSequenceClassification.from_pretrained(reference_dir).to(device).eval()
    light = AutoModelForSequenceClassification.from_pretrained(light_dir).to(device).eval()
    b2 = AutoModel.from_pretrained(b2_model[0], revision=b2_model[1]).to(device).eval()
    dim = reference.config.hidden_size
    b3b = _b3b_network(dim).to(device).eval()  # the time does not depend on the weights

    rng = np.random.default_rng(0)
    stores = {}
    for name, size in STORE_SIZES.items():
        records = rng.normal(size=(size, dim)).astype(np.float32)
        records /= np.linalg.norm(records, axis=1, keepdims=True)
        stores[name] = HistoryStore(size, dim)
        for i, record in enumerate(records):
            stores[name].add(record, 0, Route.FULL, i)

    times: dict[str, list[float]] = {}

    def timed(part: str, call, keep: bool):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = call()
        if device == "cuda":
            torch.cuda.synchronize()
        if keep:
            times.setdefault(part, []).append((time.perf_counter() - start) * 1000)
        return result

    def encode(tokenizer, text):
        return tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)

    with torch.inference_mode():
        for i, text in enumerate(texts[: WARMUP + n_timed]):
            keep = i >= WARMUP
            enc, light_enc, b2_enc = encode(ref_tok, text), encode(light_tok, text), encode(b2_tok, text)
            full = timed("reference", lambda: reference(**enc).logits.argmax(-1).item(), keep)
            timed("light", lambda: light(**light_enc).logits.argmax(-1).item(), keep)
            timed(
                "b2_embed",
                lambda: mean_pool(b2(**b2_enc).last_hidden_state, b2_enc["attention_mask"]).cpu(),
                keep,
            )
            for k in W3_LAYERS:
                hidden = timed(f"prefix_l{k}", lambda: bert_prefix(reference, enc, k), keep)
                logits = timed(f"rest_l{k}", lambda: bert_rest(reference, hidden, k), keep)
                if logits.argmax(-1).item() != full:
                    raise RuntimeError(f"prefix + rest at layer {k} disagrees with the whole model")
                sig = timed(
                    f"signature_l{k}",
                    lambda: mean_pool(hidden, enc["attention_mask"])[0].cpu().numpy(),
                    keep,
                )
            sig_on_device = torch.tensor(sig, device=device)
            timed("b3b", lambda: torch.sigmoid(b3b(sig_on_device)).item(), keep)
            for name, store in stores.items():
                timed(f"lookup_{name}", lambda: store.nearest(sig), keep)
                timed(f"upkeep_{name}", lambda: store.add(sig, 0, Route.FULL), keep)

    return {
        "n_timed": n_timed,
        "warmup": WARMUP,
        "median_ms": {part: float(np.median(v)) for part, v in times.items()},
        "p90_ms": {part: float(np.quantile(v, 0.9)) for part, v in times.items()},
    }
