"""The people, proved hard (M01 Prompt 10).

Same seed -> same person, always. Distinct seeds -> distinct people.
Every athlete finite and inside the frozen ranges. Population sanity:
the forty dev seeds should be centered near 1.0 on recovery multipliers
— if the mean drifts somewhere weird, the lognormal parameters are
wrong, and better to know on a forty-person sample than a
five-hundred-athlete corpus.
"""

import numpy as np

from tll.athlete import DEV_SEEDS, build_athlete
from tll import config


def test_same_seed_byte_identical_athlete():
    a = build_athlete(1001)
    b = build_athlete(1001)
    assert a.athlete_id == b.athlete_id
    assert np.array_equal(a.recovery_mult, b.recovery_mult)
    assert a.sensitivity == b.sensitivity
    assert a.grip_test_bias == b.grip_test_bias
    assert a.rpe_bias == b.rpe_bias
    assert a.soreness_bias == b.soreness_bias


def test_forty_dev_seeds_give_forty_distinct_people():
    roster = [build_athlete(s) for s in DEV_SEEDS]
    assert len(roster) == 40
    ids = [a.athlete_id for a in roster]
    assert len(set(ids)) == 40
    sigs = {tuple(np.round(a.recovery_mult, 9)) for a in roster}
    assert len(sigs) == 40, "two dev athletes share identical recovery vectors"


def test_every_athlete_finite_and_in_frozen_ranges():
    for s in DEV_SEEDS:
        a = build_athlete(s)
        assert np.all(np.isfinite(a.recovery_mult))
        assert np.isfinite(a.sensitivity)
        assert all(np.isfinite([a.grip_test_bias, a.rpe_bias, a.soreness_bias]))
        assert a.recovery_mult.shape == (len(config.CHANNEL_NAMES),)
        assert a.recovery_mult.min() > 0  # lognormal: strictly positive
        lo, hi = config.SENSITIVITY_CLIP
        assert lo <= a.sensitivity <= hi


def test_population_recovery_multipliers_near_one():
    # The spec says the population is centered near 1.0, and since the
    # factory is fully deterministic from seeds, the mean of means should
    # land essentially ON 1.0 — reproducibility demands it. Tight
    # tolerance, no excuses.
    roster = [build_athlete(s) for s in DEV_SEEDS]
    mean_of_means = float(np.mean([a.recovery_mult.mean() for a in roster]))
    assert abs(mean_of_means - 1.0) < 0.005


def test_population_sensitivity_centered():
    roster = [build_athlete(s) for s in DEV_SEEDS]
    sens = np.array([a.sensitivity for a in roster])
    assert abs(sens.mean() - 1.0) < 0.1  # clipped normal(1.0, 0.15), n=40
    assert (sens >= 0.6).all() and (sens <= 1.4).all()


def test_bias_fields_drawn_and_finite():
    a = build_athlete(1001)
    # Bias fields are declared and drawn now even though nothing consumes
    # them until the observables milestone (M02).
    for b in (a.grip_test_bias, a.rpe_bias, a.soreness_bias):
        assert np.isfinite(b)
        assert abs(b) < 1.0  # normal(0, 0.2): |b| >= 1 is a 5-sigma event
