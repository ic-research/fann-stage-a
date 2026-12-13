"""The W2 burst split, on made-up images."""

from quotient.familiarity import w2_data


def _images(n_bursts=40, per_burst=3):
    return [
        {"id": f"{b:03d}-{i}", "seq_id": f"s{b:03d}", "date_captured": f"2011-01-{b % 28 + 1:02d} 00:00:0{i}"}
        for b in range(n_bursts)
        for i in range(per_burst)
    ]


def test_whole_bursts_go_to_one_split_in_the_declared_shares():
    splits = w2_data.burst_splits(_images())
    bursts = {name: {i.split("-")[0] for i in ids} for name, ids in splits.items()}
    assert [len(bursts[n]) for n in ("fit", "risk_control", "test")] == [10, 10, 20]
    assert not (bursts["fit"] & bursts["risk_control"]) and not (bursts["fit"] & bursts["test"])
    assert sum(len(v) for v in splits.values()) == 120


def test_a_split_is_in_capture_order_and_repeatable(tmp_path):
    images = _images()
    splits = w2_data.burst_splits(images)
    when = {im["id"]: (im["date_captured"], im["id"]) for im in images}
    for ids in splits.values():
        assert ids == sorted(ids, key=when.get)
    first = w2_data.write_splits(tmp_path / "s.json", images)
    assert w2_data.write_splits(tmp_path / "s.json", list(reversed(images))) == first
