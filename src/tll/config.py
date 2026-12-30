"""The decisions file — frozen constants, chosen once, before any results.

Preregistration discipline applied to the simulator: nothing in this
module changes after results exist. Every constant instantiates a
ruling from the frozen docs (README.md, CHANNELS.md, BENCHMARK.md).

Ordering ruling: CHANNEL_NAMES is the index space for every vector and
matrix in this project. A silent re-sort would scramble the physics
without crashing anything, so the list is a frozen constant, not a
convention.
"""

import numpy as np

CHANNEL_NAMES = ("grip", "connective", "cardiovascular", "decision")
"""The four hidden fatigue channels, in frozen index order.

Every vector/matrix in the project points into this order:
  index 0 = grip / isometric fatigue
  index 1 = connective-tissue fatigue
  index 2 = cardiovascular fatigue
  index 3 = decision load
"""

DECAY_TAU_HOURS = {
    "grip": 6.0,
    "connective": 96.0,
    "cardiovascular": 20.0,
    "decision": 40.0,
}
"""Per-channel decay timescale in hours (the constant in the exponential
decay x * exp(-24/tau) applied once per camp day).

Instantiates the timescale words in CHANNELS.md:
  grip           ~6h  — "hours": grip/isometric fatigue clears fast
  connective     ~96h — "days": tendons/joints heal on multi-day scales
  cardiovascular ~20h — "about a day": aerobic system resets overnight-ish
  decision       ~40h — "overnight-slow": mental/decision load decays slowest
"""

CAMP_DAYS = 84
"""A camp is twelve weeks (84 days). Asserted by every camp structure,
never assumed."""

ROUND_TYPES = ("drilling", "hardrolling", "lightrolling", "conditioning", "strength")
"""The five round types, fixed list — same frozen-constant reasoning as
CHANNEL_NAMES."""


def _index(name: str) -> int:
    return CHANNEL_NAMES.index(name)


COUPLING_MATRIX = np.zeros((4, 4), dtype=float)
# Zeros on the diagonal: a channel does not push on itself — that is
# what decay and load deposits are for. Off the diagonal, small numbers,
# every entry with a physical story (a coupling nobody can explain is a
# parameter we can't defend at benchmark time).
#
# Each entry: COUPLING_MATRIX[pushed][pusher].
COUPLING_MATRIX[_index("grip"), _index("connective")] = 0.02
# connective pushes grip up: elbow microdamage weakens isometric frames.
COUPLING_MATRIX[_index("cardiovascular"), _index("connective")] = 0.02
# connective pushes cardio up: sore joints change how you move and burn you faster.
COUPLING_MATRIX[_index("cardiovascular"), _index("decision")] = 0.03
# decision pushes cardio up by 0.01 — hesitation on the mat reads as extra work.
COUPLING_MATRIX[_index("decision"), _index("cardiovascular")] = 0.01
# cardio pushes decision up by 0.03 — a gassed brain makes worse choices.


# ---------------------------------------------------------------------------
# M02 — the observable layer's frozen constants. Same discipline as above:
# every number lands here BEFORE any sensor code runs, each with its story.
# ---------------------------------------------------------------------------

ROUND_DEPOSITS = {
    "drilling": {"grip": 0.060, "connective": 0.048, "cardiovascular": 0.036, "decision": 0.024},
    "hardrolling": {"grip": 0.180, "connective": 0.168, "cardiovascular": 0.180, "decision": 0.120},
    "lightrolling": {"grip": 0.090, "connective": 0.072, "cardiovascular": 0.084, "decision": 0.048},
    "conditioning": {"grip": 0.024, "connective": 0.036, "cardiovascular": 0.228, "decision": 0.030},
    "strength": {"grip": 0.132, "connective": 0.144, "cardiovascular": 0.060, "decision": 0.018},
}
"""Per-minute hidden-channel deposits by round type (CHANNEL_NAMES keys).

The physics the day loop consumes: a round of type T lasting m minutes
deposits ROUND_DEPOSITS[T][channel] * m into that channel, before decay
and coupling. Hand-calibrated 2026-12-29 (M02 P8, BEFORE any study ran)
so a mixed camp holds connective near its 3-4 steady state: a mixed
training day deposits ~0.6 connective, and the 96h tau accumulates
~4.5x the daily deposit. Grip (6h tau) sits near its ~1.0 daily deposit
and spikes on hard days; decision rides ~2 with the context extras.
Re-run the realism battery if amended — never tuned silently."""

POSITIONS = ("guard", "mount", "back", "side-control", "standing")
"""The position mix list, frozen — same frozen-constant reasoning as
ROUND_TYPES. 'guard' and 'side-control' are the defensive (bad) positions
the decision-load story keys on."""

PARTNER_TIERS = ("lower", "similar", "advanced")
"""Partner skill tier, frozen list. 'advanced' partners raise decision
deposit: fighting uphill all round."""

POSITION_MIX_CONCENTRATION = 12.0
"""Dirichlet concentration for the per-round position mix draw. Higher =
more lopsided mixes. Hand-set 2026-12-29 (M02 P8); makes guard-heavy
rounds common, uniform mixes rare."""

DEFENSIVE_POSITION_DECISION_RATE = 0.05
"""Per-minute decision-channel deposit rate for each defensive position
share (guard, side-control). The decision fatigue story: fighting out of
bad positions is thinking under threat."""

ADVANCED_PARTNER_DECISION_RATE = 0.04
"""Per-minute decision-channel deposit rate when the partner tier is
'advanced'. Fighting someone better is chess at speed."""

TYPE_CONFUSION_ADJACENCY = {
    "drilling": ("conditioning",),
    "conditioning": ("drilling", "strength"),
    "strength": ("conditioning",),
    "hardrolling": ("lightrolling",),
    "lightrolling": ("hardrolling",),
}
"""The only directions round-type confusion may flow (M02 P7 ruling):
hardrolling<->lightrolling (how fast was it really?), drilling<->conditioning
(the line is pace), strength<->conditioning (circuit work blurs both).
hardrolling NEVER reads as strength — the categories are too different."""

TYPE_CONFUSION_RATE = 0.06
"""Per-round probability the observed type is confused toward ONE adjacent
type (drawn uniformly among the adjacency entries). Small: mislabels exist
in real logs but are the exception. Hand-set 2026-12-29."""

BODY_PARTS = ("shoulders", "elbows_lower_arm", "hips_groin", "knees",
              "lower_back", "neck", "wrists_hands", "ankles_feet")
"""The soreness map's part list, frozen (M02 P11, constant-not-convention).
Eight parts, enough to carry a pattern, few enough to eyeball."""

ROUND_BODY_PROFILE = {
    "drilling":      {"shoulders": 0.1, "elbows_lower_arm": 0.2, "hips_groin": 0.1,
                      "knees": 0.1, "lower_back": 0.2, "neck": 0.0,
                      "wrists_hands": 0.2, "ankles_feet": 0.1},
    "hardrolling":   {"shoulders": 0.2, "elbows_lower_arm": 0.15, "hips_groin": 0.15,
                      "knees": 0.1, "lower_back": 0.15, "neck": 0.1,
                      "wrists_hands": 0.1, "ankles_feet": 0.05},
    "lightrolling":  {"shoulders": 0.15, "elbows_lower_arm": 0.1, "hips_groin": 0.15,
                      "knees": 0.1, "lower_back": 0.1, "neck": 0.05,
                      "wrists_hands": 0.15, "ankles_feet": 0.2},
    "conditioning":  {"shoulders": 0.1, "elbows_lower_arm": 0.05, "hips_groin": 0.1,
                      "knees": 0.2, "lower_back": 0.1, "neck": 0.0,
                      "wrists_hands": 0.05, "ankles_feet": 0.4},
    "strength":      {"shoulders": 0.3, "elbows_lower_arm": 0.15, "hips_groin": 0.1,
                      "knees": 0.1, "lower_back": 0.2, "neck": 0.05,
                      "wrists_hands": 0.1, "ankles_feet": 0.0},
}
"""Per-type body-part load profiles (M02 P11). Each row sums to 1.0.
These shape WHERE connective load lands: a conditioning-heavy camp
concentrates soreness in knees/ankles, a strength camp in shoulders/
lower back. Rows are shares, not rates — the connective STATE scales
them."""

SORENESS_SCALE = 1.2
"""Soreness report units per unit of connective state (0-4) at the
 athlete's average share. Hand-set so a crushed connective channel
 (state 4) with a typical part share (~0.15) reports ~0.7 — sore but
 on the 0-10 scale's plausible low end."""

SLEEP_BASE_HOURS = 7.5
"""Reported sleep for a fresh athlete before noise. Roster-average
 plausible; per-athlete variation comes from the noise draw, not a
 second base — one base, one story."""

SLEEP_DECISION_DRAIN_HOURS = 0.35
"""Hours of reported sleep lost per unit (0-4) of decision state.
Gassed brains wreck sleep — CHANNELS' decision story at the sensor
layer. 4.0 decision -> -1.4h, enough to matter against the band."""

SLEEP_CARDIO_DRAIN_HOURS = 0.25
"""Hours of reported sleep lost per unit (0-4) of cardio state.
Gassed bodies wreck sleep too. 4.0 cardio -> -1.0h."""

SLEEP_BAND = (4.5, 10.0)
"""Sane reporting band for sleep hours; clipped like the state range."""

SENSOR_SIGMA = {
    "rpe": 1.5,
    "minutes": 1.0,
    "soreness": 0.30,
    "grip_test": 0.10,
    "sleep": 0.35,
}
"""Per-sensor noise sigmas, frozen (M02). rpe = 1.5 is chosen so the
roster RPE-vs-truth correlation can land INSIDE the plausible band
[0.5, 0.85] rather than hugging its clean edge — a perception number
reported on a 10-point scale by a gassed human is noisy, and a sigma
that flatters the estimator is a leak. grip_test is the SMALLEST — a
dynamometer measurement, not a feeling (CHANNELS ruling: grip is the
most observable channel; test_observables proves the ordering)."""

RPE_BASE = 1.0
"""RPE floor before load scaling (the round happened, it cost something)."""

RPE_PER_UNIT_LOAD = 2.0
"""RPE points per unit of total round deposit (post-recalibration
deposits). A 6-minute hardrolling round carries ~3.9 total deposit, so
its raw reading is ~8.8 — hard rounds brush the ceiling and clip
sometimes, exactly like real logs. A 12-minute drilling round lands
~5. Hand-set 2026-12-29 alongside the ROUND_DEPOSITS recalibration, so
the PAIR (deposits, scale) is one dated decision. If the M02 realism
band (roster RPE-vs-truth r in [0.5, 0.85]) fails after this, THESE
constants come to Novan for a dated amendment — never tuned silently."""

DAILY_SENSOR_MISS_RATES = {"soreness": 0.10, "sleep": 0.08, "grip_test": 0.05}
"""Per-day probability each daily sensor's report is skipped entirely
(independent draws, own rng paths). Grip test skipped least: it's a
formal protocol, people show up for it. Absence is data (M02 P14)."""
