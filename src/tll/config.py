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
