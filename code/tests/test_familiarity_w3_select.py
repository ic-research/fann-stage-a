"""Tests for W3 calibration phase 4. CPU only, on made-up arrays and costs."""

import numpy as np
import pytest

from quotient.familiarity import w3_fit as wf
from quotient.familiarity import w3_select as ws
from quotient.familiarity.policy import Route

pytest.importorskip("torch")

MS = {
    "reference": 6.0,
    "light": 3.0,
    "b2_embed": 7.0,
    "b3b": 0.2,
    **{f"prefix_l{k}": k * 0.5 for k in (3, 6, 9)},
    **{f"rest_l{k}": 6.0 - k * 0.5 for k in (3, 6, 9)},
    **{f"signature_l{k}": 0.2 for k in (3, 6, 9)},
    **{f"{p}_{n}": 0.1 for p in ("lookup", "upkeep") for n in ("1000", "all")},
}


def _unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_semantic_cache_reuses_only_similar_inputs_and_stores_only_misses():
    emb = _unit(np.array([[1.0, 0.0], [1.0, 0.001], [0.0, 1.0], [1.0, 0.0]]))
    y = np.array([5, 6, 7, 8])
    routes, outputs = ws.semantic_cache(emb, y, 0.99, None)
    assert routes.tolist() == [Route.FULL, Route.REUSE, Route.FULL, Route.REUSE]
    assert outputs.tolist() == [5, 5, 7, 5]
    routes, _ = ws.semantic_cache(emb, y, None, None)
    assert (routes == Route.FULL).all()


def _row(name, n_routed, n_false, saving):
    return {"name": name, "n_routed": n_routed, "n_false": n_false, "saving": saving}


def test_choose_takes_the_greatest_saving_among_safe_candidates():
    rows = [_row("safe", 900, 0, 0.2), _row("unsafe", 2000, 100, 0.6), _row("never", 0, 0, 0.0)]
    assert ws.choose(rows, 3)["selected"] == "safe"


def test_choose_routes_nothing_rather_than_cost_more_than_b0():
    rows = [_row("safe_but_slow", 900, 0, -0.1), _row("never", 0, 0, 0.0)]
    assert ws.choose(rows, 2)["selected"] is None


def test_best_baseline_must_meet_the_quality_tolerance():
    rows = {
        "B0": {"agreement_with_b0": 1.0, "mean_cost_ms": 6.0},
        "B3": {"agreement_with_b0": 0.995, "mean_cost_ms": 5.0},
        "B4": {"agreement_with_b0": 0.94, "mean_cost_ms": 3.0},
    }
    assert ws.best_baseline(rows) == "B3"


def test_select_all_runs_every_declared_candidate():
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 4, n)
    arrays = {
        "split": np.repeat([0, 1], n // 2).astype(np.int8),
        "gold": y,
        "y_full": y.copy(),
        "y_light": y.copy(),
        "light_logits": rng.normal(size=(n, 4)).astype(np.float32),
        "loss_ref": rng.random(n).astype(np.float32),
        "text_sha256": np.array([str(i).encode() for i in range(n)], dtype="S64"),
        "slice_emb": _unit(rng.normal(size=(n, 4))),
        "b2_emb": _unit(rng.normal(size=(n, 8))),
        **{f"sig_l{k}": _unit(rng.normal(size=(n, 8))) for k in (3, 6, 9)},
    }
    fit, weights = wf.fit_all(arrays)
    result = ws.select_all(arrays, fit, weights, MS)
    assert sum(len(c["candidates"]) for c in result["system"].values()) == 72
    assert sum(len(c["candidates"]) for c in result["B2"].values()) == 16
    assert len(result["B3"]["candidates"]) == 9
    assert sum(len(c["candidates"]) for c in result["B3b"].values()) == 27
    assert result["n_risk_control"] == 300
    assert result["fixed"]["B0"]["saving"] == 0.0
    assert result["fixed"]["B4"]["saving"] == pytest.approx(0.5)
