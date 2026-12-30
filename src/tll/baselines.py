"""The incumbents — ACWR, Foster monotony, Foster strain.

RESPECT-THE-INCUMBENT RULING: these are the methods the challenger
must beat at benchmark time, so they get honest, well-tested,
fully-receipted code. A strawman incumbent wins the benchmark and
loses the science.

All three read the OBSERVED log only — the same inputs, the same gaps,
the same missing-data conditions the estimator will face. The gap
semantics are the frozen design doc's (docs/baselines_design.md, dated
BEFORE any results): windows use PRESENT days only, record their
presence count alongside every output, and NEVER interpolate —
interpolation would manufacture the one thing the benchmark measures
(grace under gaps).

MINUTES-TO-LOAD RULING: daily load = sum over observed rounds of
minutes x the M01 type load factor (drilling 0.010, hardrolling 0.030,
lightrolling 0.015, conditioning 0.020, strength 0.015 per minute) —
the same frozen factors the runner's truth side uses, so the baselines
and the corpus speak one load language.
"""

from dataclasses import dataclass

import numpy as np

TYPE_LOAD_FACTOR = {
    "drilling": 0.010,
    "hardrolling": 0.030,
    "lightrolling": 0.015,
    "conditioning": 0.020,
    "strength": 0.015,
}
"""M01's frozen per-minute load factors — shared with the runner, not
re-invented here. A baseline with its own private load scale is a
different race."""

ACUTE_WINDOW = 7
CHRONIC_WINDOW = 21
ACUTE_MIN_PRESENT = 3
CHRONIC_MIN_PRESENT = 12
"""The coupled 7d/28d shape (design doc, frozen): acute = mean daily
load over the trailing 7 days, chronic = mean over the trailing 28
WITH the acute week inside it (coupled, Gabbett's rolling-average
form). Presence floors: 3 of 7 and 12 of 28 — below them the ratio is
None, not a number wearing confidence."""


@dataclass(frozen=True)
class DailyLoads:
    """The observed log reduced to per-day loads. `present` marks days
    the log actually covers; a rest day with a logged zero is present,
    a day absent from the log is not — the distinction the gap
    semantics turn on."""

    loads: dict[int, float]      # day_index -> daily load (present days only)
    present: set[int]


def daily_loads(observed: dict[int, list[tuple[str, int]]]) -> DailyLoads:
    """observed: day_index -> [(round_type, minutes), ...] as the
    observed log carries it (missed rounds are absent by construction —
    the miss record never backfills)."""
    loads: dict[int, float] = {}
    for day, rounds in observed.items():
        loads[day] = float(sum(TYPE_LOAD_FACTOR[t] * m for t, m in rounds))
    return DailyLoads(loads=loads, present=set(loads))


def acwr(loads: DailyLoads, day_index: int) -> tuple[float | None, int, int]:
    """The coupled ACWR at `day_index`, trailing windows INCLUSIVE of
    the day. Returns (ratio or None, acute_present, chronic_present) —
    the presence counts travel with the number so no consumer can
    mistake a 2-of-7 acute for a healthy one."""
    acute_days = [d for d in range(day_index - ACUTE_WINDOW + 1,
                                   day_index + 1) if d in loads.present]
    chronic_days = [d for d in range(day_index - CHRONIC_WINDOW + 1,
                                     day_index + 1) if d in loads.present]
    if len(acute_days) < ACUTE_MIN_PRESENT or len(chronic_days) < CHRONIC_MIN_PRESENT:
        return None, len(acute_days), len(chronic_days)
    acute = float(np.mean([loads.loads[d] for d in acute_days]))
    chronic = float(np.mean([loads.loads[d] for d in chronic_days]))
    if chronic == 0.0:
        return None, len(acute_days), len(chronic_days)
    return acute / chronic, len(acute_days), len(chronic_days)


@dataclass(frozen=True)
class WeekBaseline:
    """One week's incumbent outputs. None + flag beats a number wearing
    confidence: a zero-variance week has no honest monotony (the design
    doc rules absence, not inf), and a week with < 2 present days has
    no honest anything."""

    week_index: int
    present_days: int
    total_load: float
    monotony: float | None
    strain: float | None
    flag: str | None


def weekly_baselines(loads: DailyLoads) -> list[WeekBaseline]:
    """Foster monotony and strain, week blocks of 7 aligned to
    day_index // 7. Monotony = mean/SD over PRESENT days; a
    zero-variance week (SD == 0 with >= 2 present) rules monotony and
    strain None with flag 'zero-variance' — never inf, never a silent
    default. Strain = monotony x total load."""
    weeks: list[WeekBaseline] = []
    max_week = (max(loads.present) // 7) if loads.present else -1
    for w in range(max_week + 1):
        days = [d for d in loads.present if d // 7 == w]
        total = float(sum(loads.loads[d] for d in days))
        if len(days) < 2:
            weeks.append(WeekBaseline(w, len(days), total, None, None,
                                      "insufficient"))
            continue
        vals = np.array([loads.loads[d] for d in days])
        mean, sd = float(vals.mean()), float(vals.std(ddof=0))
        if sd == 0.0:
            weeks.append(WeekBaseline(w, len(days), total, None, None,
                                      "zero-variance"))
            continue
        monotony = mean / sd
        weeks.append(WeekBaseline(w, len(days), total, monotony,
                                  monotony * total, None))
    return weeks
