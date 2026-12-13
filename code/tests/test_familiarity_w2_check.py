"""The W2 quick check, on made-up signatures."""

import numpy as np

from quotient.familiarity import w2_check

A, B = [1.0, 0.0], [0.0, 1.0]


def test_only_full_route_photos_enter_the_store():
    signatures = np.array([A, A, B, A], dtype=np.float32)
    labels = np.array([1, 2, 3, 1])
    # Photo 2 reuses photo 1 (wrong label), photo 3 is new, photo 4 reuses photo 1 (right label).
    assert w2_check.replay_reuse(signatures, labels, 0.01, None) == (2, 1)


def test_a_store_of_one_forgets_the_older_photo():
    signatures = np.array([A, B, A], dtype=np.float32)
    assert w2_check.replay_reuse(signatures, np.array([1, 2, 1]), 0.01, 1) == (0, 0)


def test_nearest_earlier_looks_back_only():
    d = w2_check.nearest_earlier(np.array([A, B, A], dtype=np.float32), chunk=2)
    assert np.isinf(d[0]) and np.allclose(d[1:], [1.0, 0.0])


def test_the_rule_needs_all_three():
    good = {"coverage": 0.4, "disagreement": 0.004, "saving": 0.3}
    assert w2_check.passes(good)
    for change in ({"coverage": 0.2}, {"disagreement": 0.01}, {"saving": 0.1}):
        assert not w2_check.passes(good | change)
