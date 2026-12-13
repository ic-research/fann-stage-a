"""The test-run analysis, checked on made-up data. No test query is read."""

import json

import numpy as np
import pytest

from quotient.familiarity import w3_frozen
from quotient.familiarity import w3_test as wt
from quotient.familiarity.w3_cache import sha256_file


def _config():
    return json.loads(w3_frozen.FROZEN_PATH.read_text())


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(80, 32))
    emb = centres[rng.integers(0, 80, n)] + rng.normal(scale=0.15, size=(n, 32))
    y = rng.integers(0, 5, n)
    light = np.where(rng.random(n) < 0.1, (y + 1) % 5, y)
    return {
        "slice_emb": (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32),
        "gold": y,
        "y_full": y.copy(),
        "y_light": light,
        "loss_ref": rng.random(n).astype(np.float32),
        "text_sha256": np.array([str(i).encode() for i in range(n)], dtype="S64"),
    }


def test_reading_the_test_file_needs_the_frozen_configuration(tmp_path):
    with pytest.raises(RuntimeError, match="locked"):
        wt.read_test_rows({}, tmp_path / "test.csv")
    assert not (tmp_path / "test.csv").exists()


def test_a_cache_from_other_models_is_refused(tmp_path):
    cache = tmp_path / "c.npz"
    cache.write_bytes(b"x")
    good = {"weights_sha256": _config()["models"]["weights_sha256"], "cache_sha256": sha256_file(cache)}
    assert wt.require_frozen_cache(good, cache)["workload"] == "W3"
    with pytest.raises(RuntimeError, match="frozen models"):
        wt.require_frozen_cache({**good, "weights_sha256": {}}, cache)


def test_every_stream_system_and_slice_gets_a_row_and_no_gate_passes():
    config = _config()
    table, streams = wt.run_all(_data(), config)
    assert len(streams) == 9
    built = sum(s["built"] for s in streams)
    assert len(table) == built * 15 * 5  # 15 systems, "all" plus four slices
    ours = [r for r in table if r["system"].startswith("system") and r["n"]]
    assert all(r["saving"] == 0.0 and r["agreement_with_b0"] == 1.0 for r in ours)
    assert all(r["saving_with_gate_running"] < 0 for r in ours)
    v = wt.verdicts(table, config)
    assert (v["gate0"], v["gate1"], v["gate2"]) == (False, False, False)


def test_lower_repetition_rates_are_built_and_never_above_natural():
    _, streams = wt.run_all(_data(), _config())
    for s in streams:
        if s["rate"] != "natural" and s["built"]:
            assert s["measured_rate"] <= float(s["rate"]) + 1e-9
            assert float(s["rate"]) <= s["natural_rate"]


def test_always_light_is_charged_the_light_cost_and_its_errors_are_counted():
    config = _config()
    table, _ = wt.run_all(_data(), config)
    row = next(r for r in table if r["system"] == "B4" and r["slice"] == "all")
    ms = config["simulated_cost_median_ms"]
    assert row["saving"] == pytest.approx(1 - ms["light"] / ms["reference"])
    assert row["n_routed"] == row["n"] and row["n_false"] > 0
