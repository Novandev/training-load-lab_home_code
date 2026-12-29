"""The people — reproducible athletes drawn from seeded rng paths.

An Athlete carries everything that varies across humans: how fast each
channel recovers (recovery multipliers), how hard training hits them
overall (sensitivity), and how miscalibrated they are about their own
effort (the bias fields, consumed by the observables milestone).

DRAW-ORDER RULING: build_athlete draws from the athlete rng path in a
FIXED ORDER — recovery multipliers first, then sensitivity, then the
three biases. If two draws ever swap places you get athletes that are
subtly wrong with no error anywhere, so the order is explicit in the
code, one draw per line, each commented.
"""

from dataclasses import dataclass

import numpy as np

from . import config
from .rng import derive_rng

ATHLETE_BIAS_NAMES = ("grip_test", "rpe", "soreness")
"""The three miscalibration biases, in frozen draw order."""


@dataclass(frozen=True)
class Athlete:
    athlete_id: int
    master_seed: int
    recovery_mult: np.ndarray  # shape (4,), lognormal per channel
    sensitivity: float  # scalar, normal(1.0, 0.15) clipped [0.6, 1.4]
    grip_test_bias: float  # normal(0, 0.2), consumed by observables (M02)
    rpe_bias: float  # normal(0, 0.2), consumed by observables (M02)
    soreness_bias: float  # normal(0, 0.2), consumed by observables (M02)


def build_athlete(seed: int) -> Athlete:
    """Build the athlete for master seed `seed`, byte-identical every time.

    All draws come from the athlete path of the rng, in the fixed order
    documented at module top. Same seed -> same person, always.
    """
    rng = derive_rng(seed, ("athlete", seed))

    # FIXED DRAW ORDER — do not reorder, do not merge draws.
    recovery_mult = rng.lognormal(mean=0.0, sigma=0.25, size=len(config.CHANNEL_NAMES))  # 1st
    sensitivity = float(np.clip(rng.normal(loc=1.0, scale=0.15), 0.6, 1.4))  # 2nd
    grip_test_bias = float(rng.normal(loc=0.0, scale=0.2))  # 3rd
    rpe_bias = float(rng.normal(loc=0.0, scale=0.2))  # 4th
    soreness_bias = float(rng.normal(loc=0.0, scale=0.2))  # 5th

    return Athlete(
        athlete_id=seed,
        master_seed=seed,
        recovery_mult=recovery_mult,
        sensitivity=sensitivity,
        grip_test_bias=grip_test_bias,
        rpe_bias=rpe_bias,
        soreness_bias=soreness_bias,
    )


DEV_SEEDS = tuple(range(1001, 1041))
"""The forty development seeds (BENCHMARK frozen seed rules:
dev 1001-1040, benchmark corpus 2001-2500)."""
