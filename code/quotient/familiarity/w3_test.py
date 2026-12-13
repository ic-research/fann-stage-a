"""The W3 test run: the frozen configuration, applied once to the official test queries.

Every entry point checks the frozen configuration before it touches test data (protocol 06).
Nothing here fits or selects anything. All costs are simulated costs.

Rules: protocol 06 (stream orders, repetition rates, slices, warm-up), 07 (metrics), 08 (gates).
"""

from __future__ import annotations

import csv
import json
import urllib.request
from pathlib import Path

import numpy as np

from quotient.familiarity import w3_frozen
from quotient.familiarity.config import ALPHA, W3_LAYERS
from quotient.familiarity.metrics import bootstrap_ci
from quotient.familiarity.policy import Route
from quotient.familiarity.streams import (
    SLICE_NAMES,
    assign_slices,
    near_repeat_flags,
    near_repeat_rate,
    subsample_to_rate,
)
from quotient.familiarity.w3_cache import (
    SLICE_EMBEDDING,
    embed,
    encode_classifier,
    label_names,
    sha256_bytes,
    sha256_file,
)

# The test file of the same pinned upstream commit as the train CSV.
TEST_CSV_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/test.csv"
)
TEST_ROWS = 3_080
REPETITION_CUTOFF = 0.85  # protocol 06: the rate is measured with the slice embedding at 0.85
QUALITY_TOLERANCE = 0.01
GATE1_SAVING = 0.20
SMALL_SLICE = 30


def read_test_rows(config: dict, path: str | Path) -> list[tuple[str, str]]:
    """Fetch and read the test queries. ``config`` must come from ``require_frozen``."""
    if config.get("workload") != "W3" or "models" not in config:
        raise RuntimeError("the frozen W3 configuration is required; the test stream stays locked")
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TEST_CSV_URL, path)
    with open(path, newline="") as f:
        rows = [(row["text"], row["category"]) for row in csv.DictReader(f)]
    if len(rows) != TEST_ROWS:
        raise ValueError(f"expected {TEST_ROWS} test rows, got {len(rows)}")
    return rows


def build_cache(
    rows: list[tuple[str, str]], reference_dir: str | Path, light_dir: str | Path, device: str = "cpu"
) -> dict[str, np.ndarray]:
    """Both models' labels, the reference loss, and the slice embedding of every query.

    No signature or B2 embedding is saved: under the frozen configuration no system routes, so
    nothing on the test stream needs them.
    """
    names = label_names(reference_dir)
    if label_names(light_dir) != names:
        raise ValueError("the two models emit different label names")
    label_id = {name: i for i, name in enumerate(names)}
    texts = [text for text, _ in rows]
    gold = np.asarray([label_id[label] for _, label in rows], dtype=np.int64)
    ref = encode_classifier(reference_dir, texts, (), device)["logits"].astype(np.float32)
    light = encode_classifier(light_dir, texts, (), device)["logits"].astype(np.float32)
    log_probs = ref - np.logaddexp.reduce(ref, axis=1, keepdims=True)
    return {
        "text_sha256": np.asarray([sha256_bytes(t.encode()) for t in texts], dtype="S64"),
        "gold": gold,
        "y_full": ref.argmax(1).astype(np.int64),
        "y_light": light.argmax(1).astype(np.int64),
        "loss_ref": (-log_probs[np.arange(len(gold)), gold]).astype(np.float32),
        "slice_emb": embed(*SLICE_EMBEDDING, texts, device),
    }


def require_frozen_cache(manifest: dict, cache_path: str | Path) -> dict:
    """The local half of the guard: the frozen file is intact and the cache used the frozen models."""
    path = w3_frozen.FROZEN_PATH
    if sha256_file(path) != w3_frozen.FROZEN_SHA256:
        raise RuntimeError(f"{path} does not match the recorded hash; the test stream stays locked")
    config = json.loads(path.read_text())
    if manifest["weights_sha256"] != config["models"]["weights_sha256"]:
        raise RuntimeError("the test cache was not built with the frozen models")
    if sha256_file(cache_path) != manifest["cache_sha256"]:
        raise RuntimeError("the test cache does not match its manifest")
    return config


def gate_running_cost(system: str, ms: dict) -> float:
    """Mean cost if a system that routes nothing still ran its own gate before the reference."""
    if system.startswith("system"):
        k, store = system.split("k=")[1].split(",N=")
        gate = ms[f"signature_l{k}"] + ms[f"lookup_{store}"] + ms[f"upkeep_{store}"]
        return ms[f"prefix_l{k}"] + gate + ms[f"rest_l{k}"]
    if system.startswith("B2"):
        store = system.split("N=")[1]
        return ms["b2_embed"] + ms[f"lookup_{store}"] + ms[f"upkeep_{store}"] + ms["reference"]
    if system.startswith("B3b"):
        k = int(system.split("k=")[1])
        if k not in W3_LAYERS:
            raise ValueError(f"unknown depth {k}")
        return ms[f"prefix_l{k}"] + ms[f"signature_l{k}"] + ms["b3b"] + ms[f"rest_l{k}"]
    if system == "B3":
        return ms["light"] + ms["reference"]
    raise ValueError(f"no gate for {system}")


def systems_on_stream(data: dict, stream: np.ndarray, config: dict) -> dict[str, dict]:
    """Routes, outputs and cost of every system on one stream, in stream order."""
    ms = config["simulated_cost_median_ms"]
    reference = ms["reference"]
    y_full, y_light = data["y_full"][stream], data["y_light"][stream]
    n = len(stream)
    full = np.full(n, Route.FULL, dtype=np.int8)

    seen: dict[bytes, int] = {}
    b1_routes, b1_outputs = full.copy(), y_full.copy()
    for i, key in enumerate(data["text_sha256"][stream]):
        if key in seen:
            b1_routes[i], b1_outputs[i] = Route.REUSE, seen[key]
        else:
            seen[key] = int(y_full[i])

    out = {
        "B0": {"routes": full, "outputs": y_full, "cost": np.full(n, reference)},
        "B1": {
            "routes": b1_routes,
            "outputs": b1_outputs,
            "cost": np.where(b1_routes == Route.FULL, reference, 0.0),
        },
        "B4": {
            "routes": np.full(n, Route.LIGHT, dtype=np.int8),
            "outputs": y_light,
            "cost": np.full(n, ms["light"]),
        },
    }
    frozen = {
        **{f"system {key}": v for key, v in config["system"].items()},
        **{f"B2 {key}": v for key, v in config["B2"].items()},
        "B3": config["B3"],
        **{f"B3b {key}": v for key, v in config["B3b"].items()},
    }
    for name, decision in frozen.items():
        if decision["selected"] != "route_nothing":
            raise NotImplementedError(f"{name} routes under this configuration; this run has no code for it")
        # Routing nothing is running the reference model, so the saving is zero (protocol 07).
        out[name] = {
            "routes": full,
            "outputs": y_full,
            "cost": np.full(n, reference),
            "saving_with_gate_running": 1.0 - gate_running_cost(name, ms) / reference,
        }
    return out


def measure(run: dict, mask: np.ndarray, y_full: np.ndarray, gold: np.ndarray, reference_ms: float) -> dict:
    """The protocol 07 metrics of one system on one slice of one stream."""
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "small": True}
    routes, outputs, cost = run["routes"][mask], run["outputs"][mask], run["cost"][mask]
    y, g = y_full[mask], gold[mask]
    routed = routes != Route.FULL
    n_routed = int(routed.sum())
    n_false = int((routed & (outputs != y)).sum())
    saving = 1.0 - cost / reference_ms
    low, high = bootstrap_ci(saving)
    return {
        "n": n,
        "small": n < SMALL_SLICE,
        "n_routed": n_routed,
        "coverage": n_routed / n,
        "n_false": n_false,
        "false_familiar_rate": n_false / n_routed if n_routed else None,
        "agreement_with_b0": float((outputs == y).mean()),
        "accuracy": float((outputs == g).mean()),
        "mean_cost_ms": float(cost.mean()),
        "saving": float(saving.mean()),
        "saving_low": low,
        "saving_high": high,
    }


def streams(data: dict, config: dict):
    """Yield (seed, rate label, measured rate, natural rate, row indices) for every test stream."""
    emb = data["slice_emb"]
    for seed in config["test_stream"]["seeds"]:
        order = np.random.default_rng(seed).permutation(len(emb))
        natural = near_repeat_rate(emb[order], REPETITION_CUTOFF)
        for rate in config["test_stream"]["repetition_rates"]:
            if rate == "natural":
                yield seed, "natural", natural, natural, order
            elif rate > natural:
                yield seed, f"{rate:.2f}", None, natural, None  # never build a rate above natural
            else:
                keep = subsample_to_rate(emb[order], rate, REPETITION_CUTOFF, seed)
                stream = order[keep]
                measured = near_repeat_rate(emb[stream], REPETITION_CUTOFF)
                yield seed, f"{rate:.2f}", measured, natural, stream


def run_all(data: dict, config: dict) -> tuple[list[dict], list[dict]]:
    """The raw table (one row per stream, system and slice) and the list of streams."""
    reference = config["simulated_cost_median_ms"]["reference"]
    cutoffs = config["slices"]
    table, listed = [], []
    for seed, rate, measured, natural, stream in streams(data, config):
        listed.append(
            {
                "seed": seed,
                "rate": rate,
                "measured_rate": measured,
                "natural_rate": natural,
                "length": None if stream is None else int(len(stream)),
                "built": stream is not None,
            }
        )
        if stream is None:
            continue
        familiar = near_repeat_flags(data["slice_emb"][stream], cutoffs["familiarity_cutoff"])
        hard = data["loss_ref"][stream] >= cutoffs["hard_loss_cutoff"]
        slices = assign_slices(familiar, hard)
        y_full, gold = data["y_full"][stream], data["gold"][stream]
        masks = {"all": np.ones(len(stream), dtype=bool)}
        masks.update({name: slices == i for i, name in enumerate(SLICE_NAMES)})
        for system, run in systems_on_stream(data, stream, config).items():
            for slice_name, mask in masks.items():
                row = {"seed": seed, "rate": rate, "system": system, "slice": slice_name}
                row.update(measure(run, mask, y_full, gold, reference))
                row["saving_with_gate_running"] = run.get("saving_with_gate_running")
                table.append(row)
    return table, listed


def verdicts(table: list[dict], config: dict) -> dict:
    """Gates 0, 1 and 2 for every system cell on every stream. A cell passes only if all streams do."""
    best = config["best_baseline"]
    if best != "B0":
        raise NotImplementedError("the Gate 1 interval is written for B0 as the best baseline")
    rows = {(r["seed"], r["rate"], r["system"], r["slice"]): r for r in table}
    keys = sorted({(r["seed"], r["rate"]) for r in table})
    cells = {}
    for cell in config["system"]:
        name = f"system {cell}"
        gate0, gate1, gate2 = [], [], []
        for seed, rate in keys:
            ours = rows[seed, rate, name, "all"]
            b1 = rows[seed, rate, "B1", "all"]
            quality_ok = 1.0 - ours["agreement_with_b0"] <= QUALITY_TOLERANCE
            gate0.append(quality_ok and ours["mean_cost_ms"] < b1["mean_cost_ms"])
            # The best baseline is B0, so the saving against it is the saving against the reference.
            rate_ok = ours["false_familiar_rate"] is None or ours["false_familiar_rate"] <= ALPHA
            gate1.append(ours["saving_low"] >= GATE1_SAVING and quality_ok and rate_ok)
            rivals = [
                rows[seed, rate, s, "familiar-hard"]
                for s in {r["system"] for r in table}
                if s == "B3" or s.startswith("B3b")
            ]
            mine = rows[seed, rate, name, "familiar-hard"]
            if not mine["n"]:
                gate2.append(False)
                continue
            rival = max(rivals, key=lambda r: (r["agreement_with_b0"], -r["mean_cost_ms"]))
            better = (
                mine["agreement_with_b0"] > rival["agreement_with_b0"]
                and mine["mean_cost_ms"] <= rival["mean_cost_ms"]
            )
            cheaper = (
                mine["agreement_with_b0"] >= rival["agreement_with_b0"]
                and mine["mean_cost_ms"] < rival["mean_cost_ms"]
            )
            gate2.append(better or cheaper)
        cells[cell] = {"gate0": all(gate0), "gate1": all(gate1), "gate2": all(gate2)}
    return {
        "cost_label": "simulated cost; Gate 1 is decided by the E5 serving measurement",
        "best_baseline": best,
        "cells": cells,
        **{g: any(c[g] for c in cells.values()) for g in ("gate0", "gate1", "gate2")},
    }
