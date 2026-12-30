"""Diagnostics tests — hand-computed to the digit, then structure.
Numbers from docs/diagnostics_design.md (frozen 2026-12-29)."""

import math

import numpy as np
import pytest

from tll.diagnostics import (DiagnosticsError, DiagnosticsRow,
                             calibration_curve, channel_diagnostics,
                             coverage, load_diagnostics_table,
                             pearson_r, rmse, write_diagnostics_table)


def test_pearson_hand_cases():
    a = np.array([1.0, 2.0, 3.0])
    assert pearson_r(a, 2 * a) == pytest.approx(1.0)
    assert pearson_r(a, -a + 4) == pytest.approx(-1.0)
    # independent hand computation: a=[1,2,3,4], b=[2,1,4,3]
    a4 = np.array([1.0, 2.0, 3.0, 4.0])
    b4 = np.array([2.0, 1.0, 4.0, 3.0])
    am, bm = a4.mean(), b4.mean()
    cov = np.sum((a4 - am) * (b4 - bm))
    r = cov / math.sqrt(np.sum((a4 - am) ** 2) * np.sum((b4 - bm) ** 2))
    assert pearson_r(a4, b4) == pytest.approx(r, abs=1e-12)
    assert r == pytest.approx(0.6, abs=1e-12)  # hand: 3 / sqrt(5*5)


def test_pearson_is_affine_invariant():
    truth = np.array([0.2, 0.9, 1.5, 2.2, 3.0])
    est = 2.0 * truth + 3.0
    assert pearson_r(est, truth) == pytest.approx(1.0)


def test_zero_variance_channel_refuses():
    flat = np.array([1.0, 1.0, 1.0, 1.0])
    with pytest.raises(DiagnosticsError, match="zero-variance"):
        pearson_r(flat, np.array([1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(DiagnosticsError):
        pearson_r(np.array([1.0, 2.0]), np.array([1.0]))


def test_rmse_hand_case_unclipped():
    est = np.array([0.0, 0.0])
    truth = np.array([3.0, 1.0])
    assert rmse(est, truth) == pytest.approx(math.sqrt(5.0))
    # the outlier is NOT forgiven: one big miss dominates the square
    est = np.array([0.0] * 10)
    truth = np.array([0.0] * 9 + [4.0])
    assert rmse(est, truth) == pytest.approx(math.sqrt(1.6))


def test_channel_diagnostics_hand_case():
    """Channels built to differ IN SHAPE: grip tracks truth exactly
    (corr 1.0, rmse 0), decision is truth's shape offset by +0.5
    (corr 1.0 — affine, rmse 0.5). Decision is deliberately
    NONLINEAR (a sinusoid among ramps): under a channel-index slip
    the correlation is computed against a ramp, and ramps-vs-sinusoid
    decorrelates — the slip has nowhere to hide."""
    decision_shape = 1.0 + 0.4 * np.sin(np.linspace(0, 3 * np.pi, 10))
    truth = np.column_stack([
        np.linspace(0.1, 1.1, 10),   # grip
        np.linspace(0.5, 1.5, 10),   # connective
        np.linspace(0.2, 1.2, 10),   # cardio
        decision_shape,              # decision
    ])
    estimates = truth.copy()
    estimates[:, 3] += 0.5
    rows = channel_diagnostics(estimates, truth)
    by_name = {r["channel"]: r for r in rows}
    assert by_name["grip"]["rmse"] == pytest.approx(0.0)
    assert by_name["decision"]["rmse"] == pytest.approx(0.5, abs=1e-9)
    assert by_name["decision"]["correlation"] == pytest.approx(1.0)
    assert by_name["grip"]["correlation"] == pytest.approx(1.0)
    assert len(rows) == 4  # all four channels, CHANNEL_NAMES order


def test_table_round_trip_and_completeness_gate(tmp_path):
    path = tmp_path / "table.csv"
    rows = [DiagnosticsRow(seed, cfg, ch, 0.5, 0.25, "deadbeef")
            for seed in (1001, 1002) for cfg in ("full", "rpe_only")
            for ch in ("grip", "decision")]
    write_diagnostics_table(rows, path)
    loaded = load_diagnostics_table(path, seeds=[1001, 1002],
                                    configs=["full", "rpe_only"],
                                    channels=["grip", "decision"])
    assert len(loaded) == 8
    assert loaded[0].correlation == pytest.approx(0.5)

    # drop one row: the completeness gate refuses, it does not pad
    with open(path, "r+", encoding="utf-8") as fh:
        lines = fh.readlines()
        del lines[3]
        fh.seek(0)
        fh.truncate()
        fh.writelines(lines)
    with pytest.raises(DiagnosticsError, match="incomplete"):
        load_diagnostics_table(path, seeds=[1001, 1002],
                               configs=["full", "rpe_only"],
                               channels=["grip", "decision"])


def test_rmse_clips_misses_at_one_scale_unit():
    """A 4.0 miss on a 0-4 hidden scale saturates the state anyway —
    clipping residuals at one scale-unit before squaring stops single
    blow-up days from dominating the number. The RMSE of the
    9-quiet-days-plus-one-4.0-miss camp should be exactly 1.0, not
    the inflated 1.2649 the unclipped square produces."""
    est = np.array([0.0] * 10)
    truth = np.array([0.0] * 9 + [4.0])
    assert rmse(est, truth) == pytest.approx(1.0)


def test_coverage_hand_case_95_band():
    """Band z = 1.96 (the DEFINITION, dated): sd 0.15 -> band 0.294;
    errors [0.2, -0.2, 0.3, 0.1] put exactly 3 of 4 inside. A 1-sigma
    band (0.15) would hold only 2 — the constant is part of the
    claim, and this test pins it."""
    errors = np.array([0.2, -0.2, 0.3, 0.1])
    sds = np.full(4, 0.15)
    assert coverage(errors, sds) == pytest.approx(0.75)
    assert coverage(errors, sds, z=1.0) == pytest.approx(0.25)


def test_coverage_refuses_missing_or_bad_sds():
    with pytest.raises(DiagnosticsError):
        coverage(np.array([0.1, 0.2]), np.array([0.1]))
    with pytest.raises(DiagnosticsError):
        coverage(np.array([0.1, 0.2]), np.array([0.1, float("nan")]))


def test_calibration_curve_bins_by_claimed_confidence():
    """Ten days: five tight (sd 0.1, errors 0.05 -> covered), five
    wide (sd 1.0, errors 0.5 -> covered). Coverage is 1.0 in every
    bin; the CONFIDENCE ordering (tight bin first) is what the curve
    records — a miscalibrated filter shows up as a bin whose actual
    falls below its claimed band."""
    rng = np.random.default_rng(11)
    sds = np.concatenate([np.full(5, 0.1), np.full(5, 1.0)])
    errors = np.concatenate([np.full(5, 0.05), rng.normal(0, 0.5, 5)])
    curve = calibration_curve(errors, sds, n_bins=2)
    assert len(curve) == 2
    assert curve[0]["claimed_sd_mean"] < curve[1]["claimed_sd_mean"]
    assert curve[0]["actual_coverage"] == pytest.approx(1.0)
    assert all(b["n"] == 5 for b in curve)
