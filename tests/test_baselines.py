"""Baseline tests — the incumbents get the challenger's rigor.

Hand-computed known cases to the digit; the coupled-window
interaction; the gap semantics from the frozen design doc; the
zero-variance ruling. A strawman incumbent wins the benchmark and
loses the science — these tests are the anti-strawman.
"""

import math

import pytest

from tll.baselines import DailyLoads, acwr, daily_loads, weekly_baselines


def one_load_day(day: int, load: float) -> tuple[str, int]:
    """A synthetic round (type, minutes) realizing `load` through the
    frozen factor table: conditioning (0.020/min) times minutes."""
    minutes = int(round(load / 0.020))
    return ("conditioning", minutes)


def loads_from(mapping: dict[int, float]) -> DailyLoads:
    return daily_loads({d: [one_load_day(d, v)]
                        for d, v in mapping.items()})


def test_acwr_hand_case_coupled_windows():
    """27 days at load 1.0, day 27 at 8.0. Acute (days 21-27) =
    (6x1+8)/7 = 2.0; chronic (days 0-27, acute inside it) =
    (27x1+8)/28 = 1.25; ratio 1.6. The hand numbers come from the
    design doc's coupled definition — an uncoupled chronic would not
    reproduce them."""
    mapping = {d: 1.0 for d in range(27)}
    mapping[27] = 8.0
    ratio, a_present, c_present = acwr(loads_from(mapping), 27)
    assert ratio == pytest.approx(1.6)
    assert (a_present, c_present) == (7, 28)


def test_acwr_presence_counts_travel_with_the_number():
    mapping = {d: 1.0 for d in range(27)}
    mapping[27] = 8.0
    del mapping[26]  # one gap inside the acute week
    ratio, a_present, c_present = acwr(loads_from(mapping), 27)
    # acute = days 21-25,27 -> (5x1+8)/6 = 13/6; chronic = days 0-25,27
    # -> (26x1+8)/27 = 34/27
    assert ratio == pytest.approx((13.0 / 6.0) / (34.0 / 27.0))
    assert (a_present, c_present) == (6, 27)


def test_acwr_refuses_below_presence_floors():
    """Eight days of history: acute floor passes but chronic (12 of
    28) cannot — the ratio is None, not a number wearing confidence."""
    mapping = {d: 1.0 for d in range(8)}
    ratio, a_present, c_present = acwr(loads_from(mapping), 7)
    assert ratio is None
    assert (a_present, c_present) == (7, 8)


def test_acwr_acute_floor_bites_first_when_sparse():
    mapping = {d: 2.0 for d in (0, 1)}  # 2 present days: below acute floor
    ratio, a_present, c_present = acwr(loads_from(mapping), 1)
    assert ratio is None
    assert a_present == 2


def test_monotony_hand_case():
    """Week of [1..7]: mean 4, SD (ddof=0) 2, monotony 2.0,
    strain = 2.0 x 28 = 56."""
    mapping = {d: float(d + 1) for d in range(7)}
    weeks = weekly_baselines(loads_from(mapping))
    assert len(weeks) == 1
    w = weeks[0]
    assert w.week_index == 0
    assert w.present_days == 7
    assert w.monotony == pytest.approx(2.0)
    assert w.strain == pytest.approx(56.0)
    assert w.flag is None


def test_zero_variance_week_rules_absence_not_inf():
    """The design doc's ruling: a zero-variance week (SD == 0, >= 2
    present) reports monotony/strain None with the flag — absence is
    data. Every day at 2.0."""
    mapping = {d: 2.0 for d in range(7)}
    w = weekly_baselines(loads_from(mapping))[0]
    assert w.monotony is None and w.strain is None
    assert w.flag == "zero-variance"
    assert w.total_load == pytest.approx(14.0)


def test_insufficient_week_rules_absence():
    mapping = {0: 3.0}
    w = weekly_baselines(loads_from(mapping))[0]
    assert w.monotony is None and w.flag == "insufficient"


def test_gaps_never_interpolate():
    """A week with a 3-day hole: monotony runs over PRESENT days only.
    Loads days 0,1,2 = 1.0 and days 3,4 = 5.0 (days 5,6 absent):
    mean = (3 + 10) / 5 = 2.6; population SD = sqrt(3*2.56 + 2*5.76)/5
    = sqrt(19.2)/5; if the code interpolated 0s into the hole the mean
    would be 13/7 and the numbers would part ways."""
    mapping = {0: 1.0, 1: 1.0, 2: 1.0, 3: 5.0, 4: 5.0}
    w = weekly_baselines(loads_from(mapping))[0]
    assert w.present_days == 5
    mean = 13.0 / 5
    var = (3 * (1.0 - mean) ** 2 + 2 * (5.0 - mean) ** 2) / 5
    assert w.monotony == pytest.approx(mean / math.sqrt(var))


def test_zero_variance_monotony_is_reported_not_hidden():
    """Foster's index reads mean/SD, and SD=0 means the ratio IS the
    limit: infinite monotony. Reporting None hides the most extreme —
    and most useful — reading a week can produce; a practitioner
    monitoring monotony wants the spike, not a hole in the table. The
    division IS the honest answer."""
    mapping = {d: 2.0 for d in range(7)}
    w = weekly_baselines(loads_from(mapping))[0]
    assert w.monotony == float("inf")
    assert w.strain == float("inf")


def test_load_language_matches_the_frozen_factor_table():
    """Hardrolling minutes weigh 3x drilling minutes — the M01 table,
    shared with the runner, not re-invented."""
    dl = daily_loads({0: [("drilling", 10), ("hardrolling", 10)]})
    assert dl.loads[0] == pytest.approx(10 * 0.010 + 10 * 0.030)


def test_acwr_wrapped_on_a_full_series():
    """Uniform load 1.0 forever: the ratio is None until the PRESENCE
    floors are met (chronic's 12 present days land at day 11), then
    1.0 forever after — the floors are presence floors, not window-
    fullness floors, per the design doc."""
    mapping = {d: 1.0 for d in range(40)}
    loads = loads_from(mapping)
    for d in range(0, 11):
        assert acwr(loads, d)[0] is None
    for d in range(11, 40):
        assert acwr(loads, d)[0] == pytest.approx(1.0)
