"""Tests for W3 calibration phase 3. CPU only, on made-up arrays."""

import numpy as np
import pytest

from quotient.familiarity import w3_fit as wf
from quotient.familiarity.config import PAIRS

torch = pytest.importorskip("torch")


def _unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_fit_view_drops_every_risk_control_row():
    arrays = {"split": np.array([0, 1, 0, 1]), "gold": np.array([10, 11, 12, 13])}
    assert wf.fit_view(arrays)["gold"].tolist() == [10, 12]


def test_temperature_recovers_a_known_value():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 2, (4000, 5))
    p = np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True))
    gold = np.array([rng.choice(5, p=row) for row in p])
    # The labels follow softmax(logits), so logits that are 3 times too sharp need T = 3.
    assert wf.fit_temperature(logits * 3.0, gold) == pytest.approx(3.0, rel=0.07)


def test_temperature_never_changes_the_label_and_softens_confidence():
    logits = np.array([[4.0, 1.0, 0.0], [0.0, 2.0, 5.0]])
    assert (wf.b3_score(logits, 2.0) < wf.b3_score(logits, 1.0)).all()
    assert ((logits / 2.0).argmax(1) == logits.argmax(1)).all()


def test_nine_candidates_from_always_to_never_light():
    cands = wf.score_candidates(np.linspace(0, 1, 101))
    assert len(cands) == 9
    assert cands[0] == {"name": "always_light", "threshold": 0.0}
    assert cands[-1] == {"name": "never_light", "threshold": None}
    assert [c["threshold"] for c in cands[1:-1]] == pytest.approx([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])


def test_b3b_learns_a_visible_rule_and_is_repeatable():
    rng = np.random.default_rng(1)
    sigs = _unit(rng.normal(size=(1500, 16)))
    target = (sigs[:, 0] > 0).astype(np.float32)
    weights = wf.train_b3b(sigs, target)
    p = wf.b3b_score(weights, sigs)
    assert ((p >= 0.5) == (target == 1)).mean() > 0.8
    again = wf.train_b3b(sigs, target)
    assert all(np.array_equal(weights[k], again[k]) for k in weights)


def test_system_thresholds_follow_the_declared_pairs():
    sigs = _unit(np.random.default_rng(2).normal(size=(300, 8)))
    cell = wf.system_thresholds(sigs, None)
    assert [(p["reuse_q"], p["light_q"]) for p in cell["pairs"]] == list(PAIRS)
    assert cell["n_distances"] == 299  # the first input has an empty store
    assert all(p["tau_reuse"] <= p["tau_light"] for p in cell["pairs"])
    assert cell["pairs"][0]["tau_reuse"] == 0.0  # a reuse quantile of 0 means no reuse


def test_a_smaller_store_cannot_bring_neighbours_closer():
    sigs = _unit(np.random.default_rng(3).normal(size=(300, 8)))
    assert wf.system_thresholds(sigs, 20)["d_median"] >= wf.system_thresholds(sigs, None)["d_median"]


def test_fit_all_ignores_the_risk_control_rows():
    rng = np.random.default_rng(4)
    n = 600
    arrays = {
        "split": np.repeat([0, 1], n // 2),
        "gold": rng.integers(0, 4, n),
        "y_full": rng.integers(0, 4, n),
        "y_light": rng.integers(0, 4, n),
        "light_logits": rng.normal(size=(n, 4)).astype(np.float32),
        **{f"sig_l{k}": _unit(rng.normal(size=(n, 8))) for k in (3, 6, 9)},
    }
    first, w1 = wf.fit_all(arrays)
    changed = {k: v.copy() for k, v in arrays.items()}
    for name, value in changed.items():
        if name != "split":
            value[n // 2 :] = value[: n // 2][::-1]
    second, w2 = wf.fit_all(changed)
    assert first == second
    assert all(np.array_equal(w1[k], w2[k]) for k in w1)
    assert len(first["system"]) == 6 and len(first["b3b"]["depths"]) == 3
