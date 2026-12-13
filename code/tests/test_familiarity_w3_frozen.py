"""The test stream stays locked unless the frozen file and both model hashes match."""

import json

import pytest

from quotient.familiarity import w3_frozen as fz
from quotient.familiarity.w3_cache import sha256_file


@pytest.fixture
def setup(tmp_path):
    dirs, hashes = {}, {}
    for role in ("reference", "light"):
        dirs[role] = tmp_path / role
        dirs[role].mkdir()
        (dirs[role] / "model.safetensors").write_bytes(role.encode())
        hashes[role] = sha256_file(dirs[role] / "model.safetensors")
    config = tmp_path / "frozen.json"
    config.write_text(json.dumps({"models": {"weights_sha256": hashes}}))
    return dirs, config


def test_matching_file_and_weights_unlock(setup):
    dirs, config = setup
    out = fz.require_frozen(dirs["reference"], dirs["light"], config, sha256_file(config))
    assert "models" in out


def test_a_missing_or_edited_file_stays_locked(setup):
    dirs, config = setup
    good = sha256_file(config)
    config.write_text(config.read_text() + " ")
    with pytest.raises(RuntimeError, match="locked"):
        fz.require_frozen(dirs["reference"], dirs["light"], config, good)
    config.unlink()
    with pytest.raises(RuntimeError, match="does not exist"):
        fz.require_frozen(dirs["reference"], dirs["light"], config, good)


def test_other_weights_stay_locked(setup):
    dirs, config = setup
    (dirs["light"] / "model.safetensors").write_bytes(b"another model")
    with pytest.raises(RuntimeError, match="light weights"):
        fz.require_frozen(dirs["reference"], dirs["light"], config, sha256_file(config))


def test_the_committed_file_matches_the_recorded_hash():
    if fz.FROZEN_SHA256 is None:
        pytest.skip("not frozen yet")
    assert sha256_file(fz.FROZEN_PATH) == fz.FROZEN_SHA256
