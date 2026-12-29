"""Camp structure, schedule statistics, miss machinery, serialization,
and the stream-independence proof (M01 Prompts 16-21).
"""

import numpy as np

from tll import config
from tll.athlete import DEV_SEEDS, build_athlete
from tll.camp import (
    Camp,
    Round,
    TrainingDay,
    generate_schedule,
    is_rest_day,
    to_json_bytes,
)


def _hand_built_camp() -> Camp:
    """One camp-shaped object built by hand for the serialization
    byte-compare."""
    days = []
    for d in range(config.CAMP_DAYS):
        if d % 7 == 6:  # rest: last day of each training week
            days.append(TrainingDay(day_index=d))
        else:
            days.append(TrainingDay(day_index=d, rounds=(Round(type="drilling", minutes=12),)))
    return Camp(athlete_id=1001, seed=1001, days=tuple(days))


# --- structure ----------------------------------------------------------


def test_hand_camp_serializes_byte_identically():
    a = _hand_built_camp()
    b = _hand_built_camp()
    assert to_json_bytes(a) == to_json_bytes(b)


def test_every_generated_camp_is_exactly_84_days():
    camp = generate_schedule(1001)
    assert len(camp.days) == config.CAMP_DAYS
    assert camp.days[0].day_index == 0
    assert camp.days[-1].day_index == config.CAMP_DAYS - 1


def test_rest_days_land_where_the_pattern_says():
    camp = generate_schedule(1001)
    for day in camp.days:
        expected_rest = day.day_index % 7 == 6  # last day of each week
        assert is_rest_day(day.day_index) == expected_rest, (
            f"day {day.day_index}: rest pattern violated — ruling is rest "
            f"on the LAST day of each training week (index % 7 == 6)"
        )
        if expected_rest:
            assert day.rounds == (), f"rest day {day.day_index} carries rounds"


def test_training_days_carry_rounds():
    camp = generate_schedule(1001)
    training = [d for d in camp.days if d.day_index % 7 != 6]
    assert len(training) == 72
    for d in training:
        assert len(d.rounds) >= 1, f"training day {d.day_index} has no rounds"


# --- schedule statistics across the dev roster --------------------------


def _roster_camps():
    return [generate_schedule(s) for s in DEV_SEEDS]


def test_round_types_match_frozen_mix_within_sampling_noise():
    camps = _roster_camps()
    counts = {t: 0 for t in config.ROUND_TYPES}
    total = 0
    for camp in camps:
        for day in camp.days:
            for r in day.rounds:
                counts[r.type] += 1
                total += 1
    assert total > 0
    for t, p in config.ROUND_TYPE_MIX.items():
        share = counts[t] / total
        # a draw, not a copy: assert within a band, not exact equality.
        assert abs(share - p) < 0.05, (
            f"{t}: share {share:.3f} vs frozen {p:.2f} — if this drifts at "
            f"40 camps, something is wrong with the sampler, not luck"
        )


def test_minute_distributions_sane_per_type():
    camps = _roster_camps()
    by_type = {t: [] for t in config.ROUND_TYPES}
    for camp in camps:
        for day in camp.days:
            for r in day.rounds:
                by_type[r.type].append(r.minutes)
    for t, mins in by_type.items():
        assert mins, f"no {t} rounds drawn across the roster"
        assert all(m >= 1 for m in mins)
        mean = float(np.mean(mins))
        assert abs(mean - config.ROUND_MINUTES_MEAN[t]) < 0.2 * config.ROUND_MINUTES_MEAN[t], (
            f"{t} minutes mean {mean:.1f} too far from frozen table "
            f"{config.ROUND_MINUTES_MEAN[t]:.1f}"
        )


# --- the miss machinery (M01 Prompt 19 zone) ----------------------------


def test_miss_machinery_implemented_and_populates_record():
    from tll.camp import draw_misses

    camp = generate_schedule(1001)
    observed = draw_misses(camp, 1001)
    scheduled = sum(len(d.rounds) for d in camp.days)
    surviving = sum(len(d.rounds) for d in observed.days)
    missed = sum(len(d.missed_rounds) for d in observed.days)
    assert surviving + missed == scheduled, "misses must move rounds, not invent them"
    assert missed > 0, "the miss record is empty — draw_misses not applied"


def test_miss_rates_plausible_no_zero_miss_athletes():
    # No athlete at zero misses (an athlete with perfect attendance makes
    # the missing-data story untested for that athlete); none near the
    # clip ceiling (0.25).
    for s in DEV_SEEDS:
        camp = generate_schedule(s)
        observed = draw_misses(camp, s)
        missed = sum(len(d.missed_rounds) for d in observed.days)
        scheduled = sum(
            len(d.rounds) + len(d.missed_rounds) for d in observed.days
        )
        rate = missed / scheduled
        assert rate > 0.0, f"seed {s} has zero misses — clip floor should prevent this"
        assert rate < 0.5, f"seed {s} miss rate {rate:.2f} implausibly high"


# --- the stream-independence proof (M01 Prompt 20) ----------------------


def test_perturbing_schedule_never_moves_the_athlete():
    a1 = build_athlete(1001)
    a2 = build_athlete(1001)  # schedule params are NOT part of the athlete path
    assert np.array_equal(a1.recovery_mult, a2.recovery_mult)
    # and nudging a schedule parameter moves the schedule, not the athlete:
    camp1 = generate_schedule(1001, rounds_per_training_day=3)
    camp2 = generate_schedule(1001, rounds_per_training_day=4)
    assert to_json_bytes(camp1) != to_json_bytes(camp2)
    a3 = build_athlete(1001)
    assert np.array_equal(a1.recovery_mult, a3.recovery_mult)


def test_athlete_seed_never_moves_the_schedule():
    camp1 = generate_schedule(1001)
    # a different athlete seed's schedule stream is independent:
    other = generate_schedule(1002)
    assert to_json_bytes(camp1) != to_json_bytes(other)
    # and rebuilding the athlete does not move this camp:
    build_athlete(9999)
    camp1_again = generate_schedule(1001)
    assert to_json_bytes(camp1) == to_json_bytes(camp1_again)
