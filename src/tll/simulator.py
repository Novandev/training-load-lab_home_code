"""The physics — hidden-state fatigue dynamics as pure functions.

A HiddenState is four numbers, one per channel (index space:
config.CHANNEL_NAMES), from 0.0 meaning fresh to 4.0 meaning crushed,
clipped to that range after every step so nothing can run away.

HARD RULES:
1. Everything here is PURE — no randomness anywhere. All randomness
   lives upstream in the athlete factory and the scheduler, so
   identical inputs give bit-identical output and this file is fully
   testable by hand.
2. This module does not know observables exist — hidden states only.
   The sensing layer arrives in M02.
"""

import numpy as np

from . import config
from .athlete import Athlete

STATE_MIN = 0.0
STATE_MAX = 4.0


def _tau_vector() -> np.ndarray:
    """Decay taus as a vector in CHANNEL_NAMES index order."""
    return np.array([config.DECAY_TAU_HOURS[name] for name in config.CHANNEL_NAMES])


TAU_VECTOR = _tau_vector()

HOURS_PER_DAY = 24.0


def step_day(x: np.ndarray, day_load: np.ndarray, athlete: Athlete,
             coupling: np.ndarray | None = None) -> np.ndarray:
    """One day of physiology for one athlete.

    The exact recurrence (this docstring version is the checkable one):

        x' = clip( x * exp(-24/tau)  +  sensitivity * (day_load + C @ x),
                   0, 4 )

    where tau is the per-channel decay vector (config.DECAY_TAU_HOURS)
    and C is the coupling matrix (config.COUPLING_MATRIX). Each channel
    decays toward zero on its own timescale, then absorbs that day's
    load deposit plus a small coupling bleed from the other channels,
    all scaled by the athlete's sensitivity. The clip is both floor and
    ceiling.

    x, day_load: shape (4,) arrays in CHANNEL_NAMES order.
    Returns the new state, shape (4,).
    """
    if coupling is None:
        coupling = config.COUPLING_MATRIX
    decayed = x * np.exp(-HOURS_PER_DAY / TAU_VECTOR)
    coupled = day_load - coupling @ x  # coupling bleed from other channels
    return np.clip(decayed + athlete.sensitivity * coupled, STATE_MIN, STATE_MAX)
