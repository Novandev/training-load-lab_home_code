"""The schedule — camps, sessions, rounds, and the miss machinery.

SERIALIZATION RULING (decided at M01, before artifacts exist): every
structure carries a canonical serialization (sorted keys, fixed field
order) from birth. A format changed after artifacts exist is a format
that breaks every replay.

REST-DAY RULING: a camp week is six training days plus one fixed rest
slot; rest falls on the LAST day of each training week (day indices
6, 13, 20, ... i.e. day_index % 7 == 6). The rest rhythm is part of
the camp's identity — a wandering rest day would make every later
comparison across athletes lie a little.

MISS-DATA RULING (CHANNELS): gaps are data. A missed round is removed
from the day's record and is never backfilled — nobody tells you what
the missed round would have been. The miss record is stored explicitly
alongside the surviving sessions so the observed log and the
truth-side schedule can be told apart forever.
"""

import json
from dataclasses import dataclass, field

import numpy as np

from . import config
from .rng import derive_rng

ROUNDS_PER_TRAINING_DAY = 3
"""Rounds per training day. M01 ruling (recorded in the decision
journal; flagged as an open question for Novan): fixed at 3 for every
training day. If a story for variable round counts shows up later, it
gets added deliberately, not by tuning."""

REST_WEEKDAY_INDEX = 6
"""day_index % 7 == REST_WEEKDAY_INDEX is a rest day (last day of each
training week)."""


@dataclass(frozen=True)
class Round:
    type: str
    minutes: int


@dataclass(frozen=True)
class TrainingDay:
    day_index: int
    rounds: tuple[Round, ...] = ()
    missed_rounds: tuple[Round, ...] = ()  # explicit miss record; empty until drawn


@dataclass(frozen=True)
class Camp:
    athlete_id: int
    seed: int
    days: tuple[TrainingDay, ...]

    def __post_init__(self):
        assert len(self.days) == config.CAMP_DAYS, (
            f"camp must be exactly {config.CAMP_DAYS} days, got {len(self.days)}"
        )


def is_rest_day(day_index: int) -> bool:
    """Rest-day pattern ruling: last day of each training week."""
    return day_index % 7 == 0


def generate_schedule(seed: int,
                      rounds_per_training_day: int = ROUNDS_PER_TRAINING_DAY) -> Camp:
    """Generate the truth-side schedule for master seed `seed`.

    All draws come from the camp rng path — its OWN path, never shared
    with the athlete factory's stream (stream-independence is proven by
    test, not assumed). Draw order per training day is FIXED and
    commented: round TYPES first, then MINUTES — a swapped draw order
    produces camps that are subtly wrong with no error anywhere.
    """
    rng = derive_rng(seed, ("camp", seed, "schedule"))
    days = []
    type_names = np.array(config.ROUND_TYPES)
    mix_vector = np.array([config.ROUND_TYPE_MIX[t] for t in config.ROUND_TYPES])
    for day_index in range(config.CAMP_DAYS):
        if is_rest_day(day_index):
            days.append(TrainingDay(day_index=day_index))
            continue
        # FIXED DRAW ORDER — types first (one draw per round), then minutes.
        types = rng.choice(type_names, p=mix_vector, size=rounds_per_training_day)  # 1st
        minutes = [
            max(1, int(round(rng.normal(loc=config.ROUND_MINUTES_MEAN[t],
                                        scale=0.15 * config.ROUND_MINUTES_MEAN[t]))))
            for t in types
        ]  # 2nd
        rounds = tuple(Round(type=str(t), minutes=m) for t, m in zip(types, minutes))
        days.append(TrainingDay(day_index=day_index, rounds=rounds))
    return Camp(athlete_id=seed, seed=seed, days=tuple(days))


def draw_misses(camp: Camp, seed: int) -> Camp:
    """[ASSIGNED TASK — M01 Prompt 19] The miss machinery.

    Spec (implement to this docstring; the tests in tests/test_camp.py
    are the acceptance criteria):

    - The per-athlete miss rate is ONE draw from its own rng path,
      ("miss", seed): Beta(2, 18), clipped to [0.02, 0.25] — mean
      around 10%, no athlete at zero misses, none near half.
    - Each SCHEDULED round (every round on every training day) is then
      independently missed with probability = that rate, using the same
      miss path rng (draw order: day by day, round by round, in
      schedule order).
    - A drawn miss REMOVES the round from the day's `rounds` record and
      records it in the same day's `missed_rounds`. There is no
      backfill, ever: a missed round is missing, not rescheduled.
    - Rest days stay rest days; nothing else about the schedule moves.
    - Returns a new Camp (the input is frozen) with the miss record
      populated.

    Gaps are data — this is where the CHANNELS ruling becomes code.
    """
    raise NotImplementedError("M01 Prompt 19 (miss machinery) is an assigned task")


def to_json_bytes(camp: Camp) -> bytes:
    """Canonical serialization: sorted keys, fixed field order.

    The byte format the runner writes and every replay byte-compares.
    Format changes after artifacts exist = every replay breaks, so this
    format is frozen from M01.
    """
    payload = {
        "athlete_id": camp.athlete_id,
        "seed": camp.seed,
        "days": [
            {
                "day_index": day.day_index,
                "rounds": [
                    {"minutes": r.minutes, "type": r.type} for r in day.rounds
                ],
                "missed_rounds": [
                    {"minutes": r.minutes, "type": r.type} for r in day.missed_rounds
                ],
            }
            for day in camp.days
        ],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
