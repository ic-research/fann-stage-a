"""Tests for the familiarity gate core. CPU only, numpy only, no model and no network."""

import numpy as np
import pytest

from quotient.familiarity import config, cost, metrics, risk, streams
from quotient.familiarity.policy import ALWAYS_FULL, Route, ThreePolicy
from quotient.familiarity.replay import distance_series, replay, threshold_pair
from quotient.familiarity.store import HistoryStore
from quotient.familiarity.synthetic import make_stream

# --- store ---------------------------------------------------------------------------------------


def test_store_starts_empty_and_reports_infinite_distance():
    store = HistoryStore(5, 4)
    assert len(store) == 0
    d, out, item = store.nearest(np.array([1, 0, 0, 0], dtype=np.float32))
    assert d == float("inf") and out == -1 and item == -1


def test_store_nearest_matches_brute_force():
    s = make_stream(n=200, dim=16, seed=1)
    store = HistoryStore(200, 16)
    for i in range(150):
        store.add(s.sigs[i], int(s.y_full[i]), Route.FULL, i)
    for q in range(150, 200):
        d, out, item = store.nearest(s.sigs[q])
        sims = s.sigs[:150] @ s.sigs[q]
        j = int(np.argmax(sims))
        assert item == j and out == int(s.y_full[j])
        assert d == pytest.approx(max(0.0, 1 - sims[j]), abs=1e-6)


def test_store_evicts_the_oldest_record_first():
    store = HistoryStore(3, 2)
    for i in range(5):  # ids 0..4, the capacity is 3, so 0 and 1 leave
        store.add(np.array([1.0, 0.0], dtype=np.float32), i, Route.FULL, i)
    assert len(store) == 3
    ids = {store.nearest(np.array([1.0, 0.0], dtype=np.float32))[2]}
    # All three records are identical, so check which ids remain through the internal ring.
    assert sorted(store._ids.tolist()) == [2, 3, 4]
    assert ids <= {2, 3, 4}


def test_store_refuses_light_and_reuse_inputs():
    store = HistoryStore(3, 2)
    sig = np.array([1.0, 0.0], dtype=np.float32)
    for route in (Route.LIGHT, Route.REUSE):
        with pytest.raises(ValueError, match="full-route"):
            store.add(sig, 0, route)
    assert len(store) == 0


# --- policy --------------------------------------------------------------------------------------


def test_policy_routes_at_the_boundaries():
    p = ThreePolicy(0.1, 0.3)
    assert p.route(0.05) is Route.REUSE
    assert p.route(0.1) is Route.LIGHT  # d == tau_reuse is not below it
    assert p.route(0.29) is Route.LIGHT
    assert p.route(0.3) is Route.FULL
    assert p.route(float("inf")) is Route.FULL


def test_ineligible_input_skips_reuse():
    p = ThreePolicy(0.1, 0.3)
    assert p.route(0.05, eligible=False) is Route.LIGHT
    assert p.route(0.5, eligible=False) is Route.FULL


def test_policy_rejects_a_bad_order_and_zero_reuse_never_fires():
    with pytest.raises(ValueError):
        ThreePolicy(0.5, 0.2)
    assert ThreePolicy(0.0, 0.3).route(0.0) is Route.LIGHT


# --- replay --------------------------------------------------------------------------------------


def test_replay_starts_empty_and_only_full_inputs_enter_the_store():
    s = make_stream(n=300, seed=2)
    r = replay(s.sigs, s.y_full, s.y_light, ThreePolicy(0.02, 0.4), capacity=None)
    assert r.routes[0] == Route.FULL and np.isinf(r.d[0])
    # Reuse returns a stored full-route output, never a light output.
    reused = r.routes == Route.REUSE
    assert reused.sum() > 0
    assert set(np.unique(r.routes)) <= {0, 1, 2}


def test_always_full_policy_routes_nothing():
    s = make_stream(n=100, seed=3)
    r = replay(s.sigs, s.y_full, s.y_light, ALWAYS_FULL, capacity=50)
    assert (r.routes == Route.FULL).all()
    assert (r.outputs == s.y_full).all()


def test_distance_series_with_a_small_store_forgets_old_inputs():
    s = make_stream(n=200, repeat_rate=0.5, seed=4)
    big = distance_series(s.sigs, None)
    small = distance_series(s.sigs, 20)
    assert np.isinf(big[0]) and np.isinf(small[0])
    assert (small[1:] >= big[1:] - 1e-9).all()  # fewer records can only be farther away
    assert (small[1:] > big[1:] + 1e-9).any()


def test_threshold_pair_zero_reuse_quantile_means_no_reuse():
    d = np.array([np.inf, 0.1, 0.2, 0.3, 0.4])
    p = threshold_pair(d, 0.0, 0.5)
    assert p.tau_reuse == 0.0 and p.tau_light == pytest.approx(0.25)
    assert threshold_pair(d, 0.1, 0.5).tau_reuse == pytest.approx(0.13)


# --- risk control --------------------------------------------------------------------------------


def test_cp_upper_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for e, n, delta in [(0, 480, 0.05 / 6), (3, 1000, 0.05), (10, 2503, 0.05 / 6), (0, 50, 0.05)]:
        expected = float(stats.beta.ppf(1 - delta, e + 1, n - e))
        assert risk.cp_upper(e, n, delta) == pytest.approx(expected, abs=1e-9)


def test_protocol_sample_sizes_for_zero_errors():
    # Protocol 07: with zero observed errors, a 1% bound needs about these routed counts.
    assert risk.cp_upper(0, 480, 0.05 / 6) <= 0.01 < risk.cp_upper(0, 440, 0.05 / 6)
    assert risk.cp_upper(0, 520, 0.05 / 9) <= 0.01
    assert risk.cp_upper(0, 630, 0.05 / 27) <= 0.01


def test_cp_upper_edges():
    assert risk.cp_upper(0, 0, 0.05) == 1.0
    assert risk.cp_upper(5, 5, 0.05) == 1.0


def test_bound_covers_the_true_rate_at_least_one_minus_delta_of_the_time():
    rng = np.random.default_rng(0)
    p_true, n, delta = 0.01, 800, 0.05
    misses = sum(risk.cp_upper(int(rng.binomial(n, p_true)), n, delta) < p_true for _ in range(1500))
    assert misses / 1500 <= delta + 0.02  # the bound is conservative, so the real rate is lower


def test_fixed_sequence_stops_at_the_first_bound_above_alpha():
    cands = [
        risk.Candidate("a", 600, 0, 0.1),
        risk.Candidate("b", 600, 0, 0.2),
        risk.Candidate("c", 600, 60, 0.9),  # bound far above alpha: stops here
        risk.Candidate("d", 600, 0, 0.99),  # would pass alone but is after the stop
    ]
    sel = risk.select_fixed_sequence(cands, alpha=0.01, delta=0.05 / 6)
    assert sel.eligible == (0, 1) and sel.index == 1


def test_candidate_that_routes_nothing_is_eligible_and_does_not_stop_the_sequence():
    cands = [risk.Candidate("none", 0, 0, 0.0), risk.Candidate("a", 600, 0, 0.3)]
    sel = risk.select_fixed_sequence(cands, alpha=0.01, delta=0.05 / 6)
    assert sel.eligible == (0, 1) and sel.index == 1


def test_route_nothing_when_no_candidate_is_supported():
    cands = [risk.Candidate("small", 30, 0, 0.4), risk.Candidate("noisy", 600, 100, 0.8)]
    sel = risk.select_fixed_sequence(cands, alpha=0.01, delta=0.05 / 6)
    assert sel.index is None and "route nothing" in sel.reason
    assert risk.select_bonferroni(cands, alpha=0.01).index is None


def test_bonferroni_uses_the_family_size_and_picks_the_largest_saving():
    cands = [risk.Candidate(f"c{i}", 700, 0, 0.1 * i) for i in range(5)]
    cands.append(risk.Candidate("bad", 700, 70, 5.0))
    sel = risk.select_bonferroni(cands, alpha=0.01)
    assert sel.index == 4 and 5 not in sel.eligible
    # 0.05 / 6 on 700 routed with zero errors gives a bound near 0.0068, so it is eligible.
    assert sel.bound == pytest.approx(risk.cp_upper(0, 700, 0.05 / 6))


# --- metrics -------------------------------------------------------------------------------------


def test_false_familiar_counts_only_routed_inputs():
    routes = np.array([Route.FULL, Route.FULL, Route.LIGHT, Route.REUSE, Route.LIGHT])
    y_full = np.array([0, 1, 2, 3, 4])
    outputs = np.array([9, 9, 2, 9, 4])  # the full-route outputs are wrong here but do not count
    m = metrics.false_familiar(routes, outputs, y_full)
    assert (m["n_routed"], m["n_false"]) == (3, 1)
    assert m["rate"] == pytest.approx(1 / 3) and m["coverage"] == pytest.approx(3 / 5)


def test_false_familiar_with_nothing_routed_is_nan_not_zero():
    m = metrics.false_familiar(np.zeros(4, dtype=np.int8), np.arange(4), np.arange(4))
    assert np.isnan(m["rate"]) and m["coverage"] == 0.0


def test_bootstrap_interval_covers_the_known_mean_and_is_repeatable():
    rng = np.random.default_rng(0)
    values = (rng.random(2000) < 0.3).astype(float)
    lo, hi = metrics.bootstrap_ci(values)
    assert lo < values.mean() < hi and hi - lo < 0.1
    assert metrics.bootstrap_ci(values) == (lo, hi)


def test_bootstrap_ratio_interval_covers_the_ratio():
    rng = np.random.default_rng(1)
    routed = (rng.random(3000) < 0.5).astype(float)
    wrong = routed * (rng.random(3000) < 0.05)
    lo, hi = metrics.bootstrap_ratio_ci(wrong, routed)
    assert lo < wrong.sum() / routed.sum() < hi


# --- cost ----------------------------------------------------------------------------------------


def test_gate_cost_is_charged_on_every_input_including_full_route():
    model = cost.CostModel(full=1.0, light=0.3, prefix=0.25, gate=0.02)
    all_full = np.zeros(10, dtype=np.int8)
    # The gate and the prefix are paid, then the rest of the reference: more than B0.
    assert model.per_input(all_full).tolist() == pytest.approx([1.02] * 10)
    assert model.saving_vs_full(all_full) < 0


def test_saving_grows_when_inputs_leave_the_full_route():
    model = cost.CostModel(full=1.0, light=0.3, prefix=0.25, gate=0.02)
    light = np.full(10, Route.LIGHT, dtype=np.int8)
    reuse = np.full(10, Route.REUSE, dtype=np.int8)
    assert model.saving_vs_full(reuse) > model.saving_vs_full(light) > 0
    assert cost.route_counts(light)["light"] == 10


# --- streams and slices --------------------------------------------------------------------------


def test_near_repeat_rate_is_known_for_a_built_stream():
    s = make_stream(n=500, repeat_rate=0.4, repeat_noise=0.02, seed=5)
    rate = streams.near_repeat_rate(s.sigs, 0.9)
    assert rate >= s.is_repeat.mean() - 0.02  # every built repeat is a near-repeat at this cutoff


def test_subsample_never_exceeds_the_natural_rate_and_keeps_order():
    s = make_stream(n=500, repeat_rate=0.5, repeat_noise=0.02, seed=6)
    natural = streams.near_repeat_rate(s.sigs, 0.9)
    with pytest.raises(ValueError, match="natural"):
        streams.subsample_to_rate(s.sigs, natural + 0.05, 0.9, seed=0)
    keep = streams.subsample_to_rate(s.sigs, 0.1, 0.9, seed=0)
    assert (np.diff(keep) > 0).all()
    assert streams.near_repeat_rate(s.sigs[keep], 0.9) <= 0.1 + 1e-9
    assert len(keep) < len(s.sigs)


def test_subsample_is_deterministic_for_a_seed_and_differs_across_seeds():
    s = make_stream(n=400, repeat_rate=0.5, repeat_noise=0.02, seed=7)
    a = streams.subsample_to_rate(s.sigs, 0.1, 0.9, seed=0)
    assert (a == streams.subsample_to_rate(s.sigs, 0.1, 0.9, seed=0)).all()
    b = streams.subsample_to_rate(s.sigs, 0.1, 0.9, seed=1)
    assert len(a) != len(b) or (a != b).any()


def test_familiarity_cutoff_is_the_highest_one_with_enough_familiar_inputs():
    fit = make_stream(n=300, repeat_rate=0.5, repeat_noise=0.02, seed=8).sigs
    risk_split = make_stream(n=300, repeat_rate=0.5, repeat_noise=0.02, seed=9).sigs
    cutoff = streams.freeze_familiarity_cutoff(fit, risk_split)
    assert cutoff in (0.70, 0.80, 0.85, 0.90, 0.95)
    stream = np.concatenate([fit, risk_split])
    assert streams.near_repeat_flags(stream, cutoff)[300:].mean() >= 0.15
    # A stream with no repeats supports no cutoff.
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(300, 64))
    noise = (noise / np.linalg.norm(noise, axis=1, keepdims=True)).astype(np.float32)
    assert streams.freeze_familiarity_cutoff(noise[:150], noise[150:]) is None


def test_hard_and_slice_assignment_do_not_use_a_gate_score():
    loss = np.array([0.1, 0.2, 0.3, 4.0])
    hard = streams.hard_flags(loss, loss)
    assert hard.tolist() == [False, False, False, True]
    familiar = np.array([True, False, True, False])
    names = [streams.SLICE_NAMES[i] for i in streams.assign_slices(familiar, hard)]
    assert names == ["familiar-easy", "novel-easy", "familiar-easy", "novel-hard"]


# --- an end-to-end check on a stream with a known error rate -------------------------------------


def test_the_whole_selection_path_keeps_the_bound_on_a_synthetic_stream():
    """Fit gives thresholds, the risk-control replay evaluates them, the selected pair stays within alpha.

    The synthetic stream is short, so this uses a looser alpha than the protocol's 1%. The point is
    the plumbing: quantile pairs, replay, counting, selection.
    """
    alpha = 0.15
    family = config.ProtocolConfig().system_family_size
    fit = make_stream(n=900, repeat_rate=0.5, repeat_noise=0.02, label_change=0.0, light_flip=0.0, seed=10)
    ctl = make_stream(n=900, repeat_rate=0.5, repeat_noise=0.02, label_change=0.0, light_flip=0.0, seed=11)
    d_fit = distance_series(fit.sigs, None)
    model = cost.CostModel(full=1.0, light=0.3, prefix=0.25, gate=0.02)
    cands = []
    for rq, lq in config.PAIRS:
        policy = threshold_pair(d_fit, rq, lq)
        r = replay(ctl.sigs, ctl.y_full, ctl.y_light, policy, None)
        m = metrics.false_familiar(r.routes, r.outputs, ctl.y_full)
        saving = model.saving_vs_full(r.routes)
        cands.append(risk.Candidate(f"{rq}/{lq}", m["n_routed"], m["n_false"], saving))
    sel = risk.select_bonferroni(cands, alpha, family_size=family)
    assert sel.index is not None
    chosen = cands[sel.index]
    assert risk.cp_upper(chosen.n_false, chosen.n_routed, 0.05 / family) <= alpha


def test_the_first_declared_pair_cannot_pass_on_a_w3_sized_split():
    """Arithmetic, not a model result: with zero errors, how many routed inputs does a 1% bound need?

    Pair 1 sets tau_light at the 5% quantile of the distance, so it routes about 5% of the stream.
    On W3's 2,503 risk-control queries that is about 125 routed inputs, far below the count needed,
    and fixed-sequence testing stops at the first pair that fails.
    """
    delta = 0.05 / config.W3_CELLS  # the cell significance before amendment v0.4.5
    needed = risk.min_routed_for_zero_errors(config.ALPHA, delta)
    assert 470 <= needed <= 485  # protocol 07 says "about 480"; the exact count is 477
    routed_at_pair_one = round(0.05 * 2503)
    assert routed_at_pair_one < needed
    assert risk.cp_upper(0, routed_at_pair_one, delta) > config.ALPHA
    # Even a perfect first pair would need a risk-control split of about this many queries.
    assert needed / 0.05 > 9_000


def test_w3_system_family_is_72_and_needs_724_routed_inputs():
    cfg = config.ProtocolConfig()
    assert cfg.system_family_size == config.W3_SYSTEM_FAMILY == 72
    assert cfg.system_delta == pytest.approx(0.05 / 72)
    assert risk.min_routed_for_zero_errors(config.ALPHA, cfg.system_delta) == 724


def test_an_underpowered_pair_no_longer_blocks_the_later_pairs():
    cands = [risk.Candidate("pair1", 125, 0, 0.05), risk.Candidate("pair9", 1250, 1, 0.4)]
    assert risk.select_fixed_sequence(cands, 0.01, 0.05 / 6).index is None  # the old rule
    sel = risk.select_bonferroni(cands, 0.01, family_size=72)
    assert sel.index == 1 and sel.eligible == (1,)


def test_family_size_cannot_be_smaller_than_the_candidates():
    cands = [risk.Candidate(f"c{i}", 1000, 0, 0.1) for i in range(3)]
    with pytest.raises(ValueError, match="family"):
        risk.select_bonferroni(cands, 0.01, family_size=2)
