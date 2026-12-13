"""Calibration phase 4 for W3: run every declared candidate on the risk-control split and select.

The candidates come from phase 3 (fit split) and the costs from the part timings. Nothing here
reads the test stream. All costs are simulated costs in milliseconds.

Rules: protocol 05 (baselines, best baseline), 06 (replay, slice cutoffs), 07 (cost, error control),
with amendment v0.4.5 for the system.
"""

from __future__ import annotations

import numpy as np

from quotient.familiarity.config import (
    ALPHA,
    B2_COSINE_THRESHOLDS,
    FAMILY_ALPHA,
    W3_LAYERS,
    W3_STORE_SIZES,
    W3_SYSTEM_FAMILY,
)
from quotient.familiarity.policy import Route, ThreePolicy
from quotient.familiarity.replay import replay
from quotient.familiarity.risk import Candidate, cp_upper, select_bonferroni
from quotient.familiarity.store import HistoryStore
from quotient.familiarity.streams import freeze_familiarity_cutoff
from quotient.familiarity.w3_fit import b3_score, b3b_score, fit_view

RISK = 1  # the split code of the risk-control split in the phase 2 cache
QUALITY_TOLERANCE = 0.01  # protocol 08: aggregate quality loss at most 1%


def risk_view(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    mask = arrays["split"] == RISK
    return {name: value[mask] for name, value in arrays.items()}


def _store_name(n: int | None) -> str:
    return "all" if n is None else str(n)


def evaluate(
    name: str,
    routes: np.ndarray,
    outputs: np.ndarray,
    cost_ms: np.ndarray,
    data: dict[str, np.ndarray],
    reference_ms: float,
    delta: float,
) -> dict:
    """One candidate's row. A candidate that routes nothing has a saving of zero (protocol 07)."""
    routed = routes != Route.FULL
    n_routed = int(routed.sum())
    n_false = int((routed & (outputs != data["y_full"])).sum())
    saving = float(1.0 - cost_ms.mean() / reference_ms) if n_routed else 0.0
    bound = cp_upper(n_false, n_routed, delta) if n_routed else None
    return {
        "name": name,
        "n_routed": n_routed,
        "n_light": int((routes == Route.LIGHT).sum()),
        "n_reuse": int((routes == Route.REUSE).sum()),
        "n_false": n_false,
        "false_familiar_rate": n_false / n_routed if n_routed else None,
        "bound": bound,
        "eligible": n_routed == 0 or bound <= ALPHA,
        "saving": saving,
        "mean_cost_ms": float(cost_ms.mean()) if n_routed else reference_ms,
        "agreement_with_b0": float((outputs == data["y_full"]).mean()),
        "accuracy": float((outputs == data["gold"]).mean()),
    }


def choose(rows: list[dict], family_size: int) -> dict:
    """The eligible candidate with the greatest saving, or "route nothing"."""
    cands = [Candidate(r["name"], r["n_routed"], r["n_false"], r["saving"]) for r in rows]
    picked = select_bonferroni(cands, ALPHA, FAMILY_ALPHA, family_size)
    index = picked.index
    # A candidate that routes nothing saves zero, so it beats any candidate that costs more than B0.
    if index is not None and rows[index]["saving"] < 0 and any(r["n_routed"] == 0 for r in rows):
        index = None
    n_eligible_routing = sum(1 for i in picked.eligible if rows[i]["n_routed"] > 0)
    return {
        "selected": None if index is None else rows[index]["name"],
        "result": None if index is None else rows[index],
        "n_eligible_routing": n_eligible_routing,
        "delta": FAMILY_ALPHA / family_size,
        "candidates": rows,
    }


def system_cells(data: dict, fit: dict, ms: dict) -> dict:
    """The familiarity gate: 12 pairs in each of 6 cells, 72 candidates (amendment v0.4.5)."""
    cells = {}
    for k in W3_LAYERS:
        for n in W3_STORE_SIZES:
            store = _store_name(n)
            key = f"k={k},N={store}"
            every = ms[f"prefix_l{k}"] + ms[f"signature_l{k}"] + ms[f"lookup_{store}"] + ms[f"upkeep_{store}"]
            by_route = np.array([ms[f"rest_l{k}"], ms["light"], 0.0])  # indexed by Route
            rows = []
            for i, pair in enumerate(fit["system"][key]["pairs"], start=1):
                policy = ThreePolicy(pair["tau_reuse"], pair["tau_light"])
                run = replay(data[f"sig_l{k}"], data["y_full"], data["y_light"], policy, n)
                rows.append(
                    evaluate(
                        f"pair{i}",
                        run.routes,
                        run.outputs,
                        every + by_route[run.routes],
                        data,
                        ms["reference"],
                        FAMILY_ALPHA / W3_SYSTEM_FAMILY,
                    )
                )
            cells[key] = choose(rows, W3_SYSTEM_FAMILY)
    return cells


def semantic_cache(
    emb: np.ndarray, y_full: np.ndarray, threshold: float | None, capacity: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """B2: reuse the nearest stored output when the cosine similarity is at least ``threshold``.

    A miss runs the reference model and enters the store, with the same FIFO rule as the gate.
    """
    store = HistoryStore(len(emb) if capacity is None else capacity, emb.shape[1])
    routes = np.empty(len(emb), dtype=np.int8)
    outputs = np.empty(len(emb), dtype=np.int64)
    for i in range(len(emb)):
        d, stored, _ = store.nearest(emb[i])
        if threshold is not None and 1.0 - d >= threshold:
            routes[i], outputs[i] = Route.REUSE, stored
        else:
            routes[i], outputs[i] = Route.FULL, y_full[i]
            store.add(emb[i], int(y_full[i]), Route.FULL, i)
    return routes, outputs


def b2_configs(data: dict, ms: dict) -> dict:
    family = len(B2_COSINE_THRESHOLDS) * len(W3_STORE_SIZES)  # 16
    configs = {}
    for n in W3_STORE_SIZES:
        store = _store_name(n)
        every = ms["b2_embed"] + ms[f"lookup_{store}"] + ms[f"upkeep_{store}"]
        rows = []
        for threshold in B2_COSINE_THRESHOLDS:
            routes, outputs = semantic_cache(data["b2_emb"], data["y_full"], threshold, n)
            cost = every + np.where(routes == Route.FULL, ms["reference"], 0.0)
            name = "never_reuse" if threshold is None else f"cos{threshold:.2f}"
            rows.append(evaluate(name, routes, outputs, cost, data, ms["reference"], FAMILY_ALPHA / family))
        configs[f"N={store}"] = choose(rows, family)
    return configs


def _light_if(scores: np.ndarray, threshold: float | None, data: dict) -> tuple[np.ndarray, np.ndarray]:
    light = np.zeros(len(scores), dtype=bool) if threshold is None else scores >= threshold
    routes = np.where(light, Route.LIGHT, Route.FULL).astype(np.int8)
    return routes, np.where(light, data["y_light"], data["y_full"])


def b3_config(data: dict, fit: dict, ms: dict) -> dict:
    scores = b3_score(data["light_logits"], fit["b3"]["temperature"])
    candidates = fit["b3"]["candidates"]
    rows = []
    for c in candidates:
        routes, outputs = _light_if(scores, c["threshold"], data)
        cost = ms["light"] + np.where(routes == Route.FULL, ms["reference"], 0.0)
        delta = FAMILY_ALPHA / len(candidates)
        rows.append(evaluate(c["name"], routes, outputs, cost, data, ms["reference"], delta))
    return choose(rows, len(candidates))


def b3b_configs(data: dict, fit: dict, weights: dict, ms: dict) -> dict:
    family = sum(len(fit["b3b"]["depths"][str(k)]["candidates"]) for k in W3_LAYERS)  # 27
    configs = {}
    for k in W3_LAYERS:
        prefix = f"l{k}."
        own = {name[len(prefix) :]: v for name, v in weights.items() if name.startswith(prefix)}
        scores = b3b_score(own, data[f"sig_l{k}"])
        every = ms[f"prefix_l{k}"] + ms[f"signature_l{k}"] + ms["b3b"]
        rows = []
        for c in fit["b3b"]["depths"][str(k)]["candidates"]:
            routes, outputs = _light_if(scores, c["threshold"], data)
            cost = every + np.where(routes == Route.FULL, ms[f"rest_l{k}"], ms["light"])
            rows.append(
                evaluate(c["name"], routes, outputs, cost, data, ms["reference"], FAMILY_ALPHA / family)
            )
        configs[f"k={k}"] = choose(rows, family)
    return configs


def fixed_baselines(data: dict, ms: dict) -> dict:
    """B0, B1 and B4 have no threshold."""
    n = len(data["y_full"])
    full = np.full(n, Route.FULL, dtype=np.int8)
    seen: dict[bytes, int] = {}
    routes, outputs = full.copy(), data["y_full"].copy()
    for i, key in enumerate(data["text_sha256"]):
        if key in seen:
            routes[i], outputs[i] = Route.REUSE, seen[key]
        else:
            seen[key] = int(data["y_full"][i])
    reference = ms["reference"]
    b1_cost = np.where(routes == Route.FULL, reference, 0.0)  # the hash lookup is not charged
    light = np.full(n, Route.LIGHT, dtype=np.int8)
    return {
        "B0": evaluate("always_full", full, data["y_full"], np.full(n, reference), data, reference, 0.05),
        "B1": evaluate("exact_cache", routes, outputs, b1_cost, data, reference, 0.05),
        "B4": evaluate(
            "always_light", light, data["y_light"], np.full(n, ms["light"]), data, reference, 0.05
        ),
    }


def best_baseline(baselines: dict[str, dict]) -> str:
    """The lowest-cost baseline that meets the quality tolerance on the risk-control split."""
    ok = {k: r for k, r in baselines.items() if 1.0 - r["agreement_with_b0"] <= QUALITY_TOLERANCE}
    return min(ok, key=lambda k: ok[k]["mean_cost_ms"])


def select_all(arrays: dict, fit: dict, weights: dict, ms: dict) -> dict:
    data = risk_view(arrays)
    system = system_cells(data, fit, ms)
    b2 = b2_configs(data, ms)
    b3 = b3_config(data, fit, ms)
    b3b = b3b_configs(data, fit, weights, ms)
    fixed = fixed_baselines(data, ms)

    # Each selected configuration competes as one baseline. "Route nothing" is B0.
    contenders = dict(fixed)
    for label, picked in [
        *[(f"B2 {k}", v) for k, v in b2.items()],
        ("B3", b3),
        *[(f"B3b {k}", v) for k, v in b3b.items()],
    ]:
        if picked["result"] is not None:
            contenders[label] = picked["result"]

    cutoff = freeze_familiarity_cutoff(fit_view(arrays)["slice_emb"], data["slice_emb"])
    return {
        "n_risk_control": int(len(data["gold"])),
        "system": system,
        "B2": b2,
        "B3": b3,
        "B3b": b3b,
        "fixed": fixed,
        "best_baseline": best_baseline(contenders),
        "slices": {
            "familiarity_cutoff": cutoff,
            "hard_loss_cutoff": float(np.quantile(data["loss_ref"], 0.75)),
        },
    }
