"""Apply the W2 quick-check rule to the fit-split cache.

    uv run --with modal modal volume get fann-stage-a w2/check/fit_cache.npz \
        runs/familiarity/w2/fit_cache.npz
    uv run --with modal modal volume get fann-stage-a w2/check/manifest.json \
        runs/familiarity/w2/manifest.json
    uv run python recipes/familiarity/w2_check.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from quotient.familiarity import w2_check, w2_data

RUN_DIR = Path("runs/familiarity/w2")


def lookup_ms(signatures: np.ndarray, size: int) -> float:
    """One nearest-neighbour search over a store of ``size``, median milliseconds on this CPU."""
    store = signatures[:size]
    times = []
    for x in signatures[:200]:
        start = time.perf_counter()
        (store @ x).argmax()
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000)


def main() -> None:
    cache = np.load(RUN_DIR / "fit_cache.npz")
    manifest = json.loads((RUN_DIR / "manifest.json").read_text())
    ids, labels, timings = cache["ids"], cache["top1"], manifest["timings_ms"]
    n = len(ids)

    by_id = {im["id"]: im for im in w2_data.load_images(RUN_DIR / "annotations")}
    seq = np.array([by_id[i]["seq_id"] for i in ids])
    order = np.argsort(seq, kind="stable")  # keeps capture order inside a burst
    same_burst = seq[order][1:] == seq[order][:-1]
    same_label = labels[order][1:] == labels[order][:-1]
    empty = np.array([by_id[i]["categories"] == ["empty"] for i in ids])
    context = {
        "photos": n,
        "next_photo_in_a_burst_has_the_same_label": float(same_label[same_burst].mean()),
        "burst_pairs": int(same_burst.sum()),
        "gold_empty_called_blank": float((cache["top1_name"][empty] == "blank").mean()),
        "gold_animal_called_blank": float((cache["top1_name"][~empty] == "blank").mean()),
    }
    print(json.dumps(context, indent=2))

    points = []
    for k in manifest["depths"]:
        signatures = cache[f"sig_{k}"].astype(np.float32)
        distances = w2_check.nearest_earlier(signatures)
        for size in w2_check.STORE_SIZES:
            gate_ms = timings[f"signature_{k}"] + lookup_ms(signatures, size or n)
            for q in w2_check.QUANTILES:
                threshold = float(np.quantile(distances[1:], q))
                reused, wrong = w2_check.replay_reuse(signatures, labels, threshold, size)
                coverage = reused / n
                point = {
                    "depth": k,
                    "store": size or "all",
                    "quantile": q,
                    "threshold": threshold,
                    "reused": reused,
                    "wrong": wrong,
                    "coverage": coverage,
                    "disagreement": wrong / reused if reused else 0.0,
                    "saving": w2_check.saving(coverage, timings["full"], timings[f"prefix_{k}"], gate_ms),
                }
                point["passes"] = w2_check.passes(point)
                points.append(point)
                print(
                    f"depth {k} store {size or 'all':>4} q {q:.2f}: reused {coverage:6.1%} "
                    f"different {point['disagreement']:6.2%} saving {point['saving']:6.1%}",
                    flush=True,
                )

    go = any(p["passes"] for p in points)
    result = {"decision": "go" if go else "no-go", "context": context, "points": points}
    (RUN_DIR / "check.json").write_text(json.dumps(result, indent=2))
    print("DECISION:", result["decision"])


if __name__ == "__main__":
    main()
