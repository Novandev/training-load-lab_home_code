"""Truth-units tests — the ruler's legality.

Hand-computed stats, the affine-invariance property that makes
z-units scale-free across athletes, and the refusal discipline:
truth-absent inputs refuse LOUDLY, never silently zero.
"""

import math

import numpy as np
import pytest

from tll.truth_units import TruthAbsentError, truth_stats, zscore


TRACE = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])


def test_truth_stats_hand_case():
    mean, sd = truth_stats(TRACE)
    assert mean == pytest.approx([2.5, 25.0])
    assert sd == pytest.approx([math.sqrt(1.25), math.sqrt(125.0)])


def test_zscore_hand_case():
    """Channel 0 of day 2 (value 3.0): z = (3 - 2.5)/sqrt(1.25)."""
    mean, sd = truth_stats(TRACE)
    z = zscore(TRACE[:, 0], mean[0], sd[0])
    assert z[2] == pytest.approx(0.5 / math.sqrt(1.25))
    assert z.mean() == pytest.approx(0.0, abs=1e-12)


def test_affine_invariance_the_scale_free_property():
    """z-scores are unchanged under per-channel affine rescaling of the
    trace — the property that makes RMSE-in-z-units comparable across
    athletes with different physiology."""
    scaled = TRACE * np.array([3.0, 0.5]) + np.array([7.0, -2.0])
    m0, s0 = truth_stats(TRACE)
    m1, s1 = truth_stats(scaled)
    z0 = zscore(TRACE[:, 1], m0[1], s0[1])
    z1 = zscore(scaled[:, 1], m1[1], s1[1])
    assert z0 == pytest.approx(z1)


def test_zero_variance_channel_refuses_loudly():
    """A constant channel has no ruler. Pretending otherwise
    manufactures certainty — the utility refuses instead."""
    flat = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    with pytest.raises(TruthAbsentError, match="zero/non-finite SD"):
        truth_stats(flat)


def test_zscore_refuses_truth_absent_stats():
    with pytest.raises(TruthAbsentError, match="truth-absent"):
        zscore(np.array([1.0, 2.0]), mean=0.0, sd=0.0)
    with pytest.raises(TruthAbsentError, match="truth-absent"):
        zscore(np.array([1.0, 2.0]), mean=float("nan"), sd=1.0)


def test_empty_trace_refuses():
    with pytest.raises(TruthAbsentError):
        truth_stats(np.zeros((0, 4)))


def test_malformed_trace_refuses():
    with pytest.raises(TruthAbsentError, match="days, channels"):
        truth_stats(np.zeros(10))
