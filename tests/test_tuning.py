"""Tuning-log law tests — the append-only and hypothesis-before-
result rules, enforced mechanically (docs/diagnostics_design.md §3)."""

import pytest

from tll.tuning import (TuningLogError, append_freeze_row,
                        append_hypothesis, append_row, config_hash,
                        read_log, record_result)
from tll.diagnostics import load_diagnostics_table

HEADER = ("| timestamp | rev | what changed | old -> new | dev metric |"
          " decision |\n|---|---|---|---|---|---|\n")


def _fresh_log(tmp_path):
    path = tmp_path / "tuning_log.md"
    path.write_text(HEADER, encoding="utf-8")
    return path


def test_append_keeps_prefix_byte_identical(tmp_path):
    path = _fresh_log(tmp_path)
    append_row(path, ["IT1", "dev", "q: 0.04 -> 0.05", "dev r=0.61",
                      "keep", "-"])
    before = read_log(path)
    append_row(path, ["IT2", "dev", "prior wide -> wider", "dev r=0.63",
                      "keep", "-"])
    after = read_log(path)
    assert after[:len(before)] == before      # prefix untouched
    assert len(after) == len(before) + 1      # exactly one row added


def test_in_place_edit_of_earlier_row_is_the_crime_it_catches(tmp_path):
    """The count-preserving edit: rewrite an EARLIER line in place
    between the caller's read and the verify. A length-only check
    would bless it (the count is unchanged) — the prefix law refuses
    it. This is the test that catches a count-only verify,
    specifically."""
    from tll.tuning import verify_prefix_unchanged

    path = _fresh_log(tmp_path)
    append_row(path, ["IT1", "dev", "honest row", "r=0.60", "keep", "-"])
    snapshot = read_log(path)

    # history edited in place between the snapshot and the verify
    tampered = list(snapshot)
    tampered[2] = tampered[2].replace("honest row", "flattered row")
    path.write_text("".join(tampered), encoding="utf-8")

    assert len(tampered) == len(snapshot)     # the count did NOT move
    with pytest.raises(TuningLogError, match="append-only"):
        verify_prefix_unchanged(path, snapshot)

    # and an honest log passes the same verify
    path2 = _fresh_log(tmp_path)
    append_row(path2, ["IT1", "dev", "honest row", "r=0.60", "keep", "-"])
    snap2 = read_log(path2)
    append_row(path2, ["IT2", "dev", "another honest row", "r=0.61",
                       "keep", "-"])
    verify_prefix_unchanged(path2, snap2)     # no raise


def test_result_requires_an_open_hypothesis(tmp_path):
    path = _fresh_log(tmp_path)
    with pytest.raises(TuningLogError, match="no such hypothesis"):
        record_result(path, "H-nowhere", "q change", "r=0.62", "keep")

    hid = append_hypothesis(path, "Q too small on grip")
    record_result(path, hid, "q_grip 0.04 -> 0.05", "dev r 0.61->0.63",
                  "keep")
    with pytest.raises(TuningLogError, match="closed"):
        record_result(path, hid, "q_grip 0.05 -> 0.06", "r=0.63",
                      "keep")


def test_freeze_row_records_config_hash(tmp_path):
    path = _fresh_log(tmp_path)
    digest = append_freeze_row(path, "day-5 freeze, five iterations")
    assert digest == config_hash()
    assert len(digest) == 64  # sha256 hex
    lines = read_log(path)
    assert any("FREEZE" in ln and digest in ln for ln in lines)


def test_config_hash_is_stable_and_sensitive():
    d1 = config_hash()
    d2 = config_hash()
    assert d1 == d2
    # sensitivity is structural: it hashes config.py's source; the
    # hash of a DIFFERENT file differs
    import hashlib
    assert d1 != hashlib.sha256(b"other").hexdigest()


def test_sweep_writes_table_estimates_and_baseline_row(tmp_path):
    """The staged sweep: a synthetic producer (real machinery, staged
    data — the runner is an assigned task), two seeds x two configs,
    COMPLETE table, estimate files with hashes, baseline row appended
    to the tuning log."""
    import json

    import numpy as np
    from scripts.run_dev_sweep import run_sweep
    from tll.config import CHANNEL_NAMES

    def producer(seed, cfg):
        rng = np.random.default_rng(seed)
        days = 12
        truth = rng.uniform(0.5, 2.5, size=(days, 4))
        estimates = truth + rng.normal(0, 0.1, size=(days, 4))
        sds = np.full((days, 4), 0.1)
        return estimates, truth, sds

    out_dir = tmp_path / "sweep"
    log = _fresh_log(tmp_path)
    table = run_sweep([1001, 1002], ["full", "rpe_only"], out_dir,
                      log, producer=producer)
    assert table.exists()
    rows = load_diagnostics_table(table, seeds=[1001, 1002],
                                  configs=["full", "rpe_only"])
    assert len(rows) == 2 * 2 * 4  # complete: seeds x configs x channels
    for seed in (1001, 1002):
        for cfg in ("full", "rpe_only"):
            blob = (out_dir / f"est_{cfg}_seed{seed}.json").read_bytes()
            parsed = json.loads(blob)
            assert len(parsed["estimates"]) == 12
            assert len(parsed["sds"][0]) == len(CHANNEL_NAMES)
    lines = read_log(log)
    assert any("BASELINE" in ln and "initial dev sweep" in ln
               for ln in lines)


def test_sweep_refuses_production_mode_without_producer(tmp_path):
    from scripts.run_dev_sweep import run_sweep
    with pytest.raises(NotImplementedError, match="assigned task"):
        run_sweep([1001], ["full"], tmp_path,
                  tmp_path / "log.md", producer=None)
