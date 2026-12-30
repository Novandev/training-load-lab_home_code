"""The observable layer — everything a gym can see, and NOTHING it can't.

EPISTEMOLOGY RULING (CHANNELS, made physical here): this module reads
the truth side (hidden states, round contexts) and emits what a log
would plausibly contain. It never writes back, never touches the
hidden trace's types, and every output lands in the DayObservation
record family — the runner (M02 P17, assigned) is the only thing that
ever puts observed and hidden bytes in the same output directory, and
it keeps them in separate files.

THE NOISE CONTRACT (one rule, every sensor):

    observable = truth_scaled_value + athlete_bias + noise

where noise comes from a PER-OBSERVABLE rng path (derive_rng with a
path naming athlete, day, and sensor). Sensors are THIN applications
of noisy_reading — no sensor owns its own noise idiom. Pathed noise is
replay math: adding a sensor in a later milestone must never reshuffle
another sensor's randomness, or every generated corpus becomes
unfaithful to its own manifest.

ABSENCE-AS-DATA RULING: a missing reading is None and serializes as an
ABSENT KEY, never as 0.0, "n/a", or NaN-with-a-wink. A present zero
and a missing reading are distinguishable at the byte level, forever.

BIAS CONSUMED-ONCE RULING: the athlete factory drew three biases
(grip_test, rpe, soreness, in that fixed order). Each is consumed
EXACTLY ONCE, in the BIAS_WIRING table below — the table is the only
place biases touch observations. A bias applied twice is a different
athlete than the factory built, silently.
"""

import json
from dataclasses import dataclass

import numpy as np

from . import config
from .athlete import Athlete
from .camp import Camp, Round, TrainingDay
from .rng import derive_rng

# --- the bias wiring table (M02 P3): complete and total, tested -----

BIAS_WIRING = {
    "grip_test": "grip_test_bias",
    "rpe": "rpe_bias",
    "soreness": "soreness_bias",
}
"""bias concept -> the Athlete field that carries it -> the one sensor
that consumes it (grip test / RPE / soreness map, one each). Complete:
every bias field the factory draws appears exactly once. Total: every
sensor with a bias reads it through this table, never from an ad-hoc
attribute line."""


# --- the day-record schema (M02 P1) ---------------------------------

@dataclass(frozen=True)
class RoundObs:
    """One observed round. Any field None = not reported (absent key on
    serialization). position_mix is a tuple of (position, share) pairs,
    sorted by position name; None = not reported."""

    round_index: int
    rpe: float | None = None
    minutes: int | None = None
    observed_type: str | None = None
    position_mix: tuple[tuple[str, float], ...] | None = None
    partner_tier: str | None = None


@dataclass(frozen=True)
class DayObs:
    """One observed day. soreness is a tuple of (part, value) pairs,
    sorted by part name, or None if the soreness report was skipped.
    A PARTIAL log (some daily sensors present, some skipped) is
    expressed by which fields are None; a FULL-MISS day would have all
    three None plus no rounds — every pair of {full, partial, present-
    zero, missing} is distinguishable (M02 P14)."""

    day_index: int
    rounds: tuple[RoundObs, ...] = ()
    soreness: tuple[tuple[str, float], ...] | None = None
    grip_test: float | None = None
    sleep_hours: float | None = None

    def to_json_bytes(self) -> bytes:
        """Canonical serialization: sorted keys, absent = absent key."""
        payload: dict = {"day_index": self.day_index}
        payload["rounds"] = []
        for r in self.rounds:
            r_dict: dict = {"round_index": r.round_index}
            if r.rpe is not None:
                r_dict["rpe"] = r.rpe
            if r.minutes is not None:
                r_dict["minutes"] = r.minutes
            if r.observed_type is not None:
                r_dict["observed_type"] = r.observed_type
            if r.position_mix is not None:
                r_dict["position_mix"] = [
                    [pos, share] for pos, share in r.position_mix]
            if r.partner_tier is not None:
                r_dict["partner_tier"] = r.partner_tier
            payload["rounds"].append(r_dict)
        if self.soreness is not None:
            payload["soreness"] = [[part, val] for part, val in self.soreness]
        if self.grip_test is not None:
            payload["grip_test"] = self.grip_test
        if self.sleep_hours is not None:
            payload["sleep_hours"] = self.sleep_hours
        return json.dumps(payload, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")


# --- the noise contract (M02 P2) ------------------------------------

def noisy_reading(seed: int, path: tuple, truth: float,
                  bias: float, sigma: float) -> float:
    """observable = truth + bias + noise, noise ~ N(0, sigma) from the
    rng path named by `path`. The ONE function every sensor reads its
    noise from — two sensors on the same day name different paths and
    so draw independent streams (proven by test, not assumed)."""
    rng = derive_rng(seed, path)
    return truth + bias + float(rng.normal(loc=0.0, scale=sigma))


def _round_half(value: float) -> float:
    """Round to the nearest half — gyms report halves (M02 P4)."""
    return float(round(value))


def _round_context(seed: int, day_index: int, round_index: int) -> tuple:
    """Draw the round's truth-side context: position mix + partner tier.

    Own rng path under ("camp", seed, "context", ...) — NEVER shared
    with the schedule stream (stream-independence). Draw order FIXED:
    mix first, then tier. Positions are reported EXACTLY (M02 P8
    config ruling: no observation noise on the mix — athletes log what
    they did; the noise lives in how it FELT, i.e. RPE)."""
    rng = derive_rng(seed, ("camp", seed, "context", day_index, round_index))
    mix = rng.dirichlet(np.full(len(config.POSITIONS),
                                config.POSITION_MIX_CONCENTRATION))
    tier = rng.choice(np.array(config.PARTNER_TIERS))
    return (tuple(sorted(zip(config.POSITIONS, (float(s) for s in mix)))),
            str(tier))


def _round_decision_extra(mix: tuple, tier: str, minutes: int) -> float:
    """The decision-channel deposit the context generates (M02 P8):
    defensive-position share and advanced partners, per minute."""
    defensive = sum(share for pos, share in mix
                    if pos in ("guard", "side-control"))
    extra = config.DEFENSIVE_POSITION_DECISION_RATE * defensive * minutes
    if tier == "advanced":
        extra += config.ADVANCED_PARTNER_DECISION_RATE * minutes
    return extra


def _round_total_deposit(round_: Round, mix: tuple, tier: str) -> float:
    """Total hidden deposit carried by one round: its per-type channel
    deposits scaled by minutes, plus the decision load its context
    generates. This is what RPE's truth scale reads."""
    return float(round_deposit_vector(round_, mix, tier).sum())


def round_deposit_vector(round_: Round, mix: tuple,
                         tier: str) -> np.ndarray:
    """The round's hidden deposit as a CHANNEL_NAMES-order vector (M02
    P8): per-type deposits scaled by minutes, plus the decision load
    its context (defensive positions, advanced partner) generates."""
    profile = config.ROUND_DEPOSITS[round_.type]
    vec = np.array([profile[ch] * round_.minutes
                    for ch in config.CHANNEL_NAMES])
    vec[config._index("decision")] += _round_decision_extra(mix, tier,
                                                            round_.minutes)
    return vec


def day_load_for(day: TrainingDay, contexts: list[tuple]) -> np.ndarray:
    """The day's total hidden load vector — the truth-side `day_load`
    the simulator's step_day consumes. This is the bridge that lets
    tests (and later the runner) drive the real physics from the real
    schedule instead of synthetic histories: deposits -> step_day ->
    hidden trace -> sensors."""
    total = np.zeros(len(config.CHANNEL_NAMES))
    for i, round_ in enumerate(day.rounds):
        total += round_deposit_vector(round_, contexts[i][0], contexts[i][1])
    return total


def day_contexts(seed: int, day: TrainingDay) -> list[tuple]:
    """The (mix, tier) context for every round of a day, in schedule
    order — the truth-side contexts the sensors observe and the day's
    load assembly consumes."""
    return [_round_context(seed, day.day_index, i)
            for i in range(len(day.rounds))]


# --- the sensors (each THIN over the contract) -----------------------

def observe_rpe(seed: int, athlete: Athlete, day_index: int,
                round_: Round, round_index: int, mix: tuple,
                tier: str) -> float:
    """Per-round RPE (M02 P4): load-scaled from the round's total
    deposit, plus the athlete's rpe_bias (consumed ONCE, via the
    wiring table), plus noise, clipped to [1, 10] and rounded to the
    HALF. The correlation with truth exists but is imperfect — that is
    the sensor's whole point."""
    truth = config.RPE_BASE + config.RPE_PER_UNIT_LOAD * _round_total_deposit(
        round_, mix, tier)
    bias = getattr(athlete, BIAS_WIRING["rpe"])
    reading = noisy_reading(
        seed, ("obs", seed, day_index, "rpe", round_index),
        truth, bias, config.SENSOR_SIGMA["rpe"])
    return float(np.clip(_round_half(reading), 1.0, 10.0))


def observe_minutes(seed: int, day_index: int, round_: Round,
                    round_index: int) -> int:
    """Observed minutes (M02 P6): true minutes plus small noise,
    rounded to whole minutes. NEAR-truth by design — minutes is the one
    observable the baselines consume raw; noisy minutes would handicap
    ACWR/monotony/strain by OUR choice, an unfair fight."""
    reading = noisy_reading(
        seed, ("obs", seed, day_index, "minutes", round_index),
        float(round_.minutes), bias=0.0, sigma=config.SENSOR_SIGMA["minutes"])
    return max(1, int(round(reading)))


def observe_type(seed: int, day_index: int, round_: Round,
                 round_index: int) -> str:
    """Observed round type (M02 P7): the true type, confused toward an
    ADJACENT type with probability TYPE_CONFUSION_RATE — never toward a
    stranger (hardrolling never reads as strength)."""
    rng = derive_rng(seed, ("obs", seed, day_index, "type", round_index))
    if rng.random() < config.TYPE_CONFUSION_RATE:
        adjacent = config.TYPE_CONFUSION_ADJACENCY[round_.type]
        return str(rng.choice(np.array(adjacent)))
    return round_.type


def observe_positions(mix: tuple, tier: str) -> tuple[tuple[str, float], ...]:
    """Observed position mix + partner tier (M02 P8): reported exactly
    (the config ruling lives in _round_context). Returned as the sorted
    pair-tuple the schema wants."""
    return mix


def observe_soreness(seed: int, athlete: Athlete, day_index: int,
                     day: TrainingDay, connective_state: float) -> tuple:
    """The soreness map (M02 P11): a PATTERN over BODY_PARTS, shaped by
    where the day's round types put connective load. The athlete's
    soreness_bias moves LEVELS, never SHAPE — added uniformly to every
    part, after the pattern is built. Skipped entirely with rate
    config.DAILY_SENSOR_MISS_RATES["soreness"] (absence is data)."""
    rng = derive_rng(seed, ("obs", seed, day_index, "soreness"))
    if rng.random() < config.DAILY_SENSOR_MISS_RATES["soreness"]:
        return None
    shares = np.zeros(len(config.BODY_PARTS))
    for round_ in day.rounds:
        profile = config.ROUND_BODY_PROFILE[round_.type]
        for i, part in enumerate(config.BODY_PARTS):
            shares[i] += profile[part] * round_.minutes
    if shares.sum() > 0:
        shares = shares / shares.sum()
    pattern = config.SORENESS_SCALE * connective_state * shares
    bias = getattr(athlete, BIAS_WIRING["soreness"])
    values = np.clip(
        pattern + bias * shares
        + rng.normal(loc=0.0, scale=config.SENSOR_SIGMA["soreness"],
                     size=len(config.BODY_PARTS)),
        0.0, 10.0)
    return tuple(sorted(zip(config.BODY_PARTS, (float(v) for v in values))))


def observe_grip_test(seed: int, athlete: Athlete, day_index: int,
                      grip_state: float) -> float | None:
    """The grip test (M02 P12): the clean channel. Smallest sigma in
    SENSOR_SIGMA — a dynamometer measurement, not a feeling; proven by
    test, cited by the Day-6 declaration table. Skipped with rate
    config.DAILY_SENSOR_MISS_RATES["grip_test"]."""
    rng = derive_rng(seed, ("obs", seed, day_index, "grip_test-miss"))
    if rng.random() < config.DAILY_SENSOR_MISS_RATES["grip_test"]:
        return None
    truth = grip_state  # scaled to test units: the state IS the scale
    bias = getattr(athlete, BIAS_WIRING["grip_test"])
    return noisy_reading(seed, ("obs", seed, day_index, "grip_test"),
                         truth, bias, config.SENSOR_SIGMA["grip_test"]) + bias


def observe_sleep(seed: int, day_index: int, decision_state: float,
                  cardio_state: float) -> float | None:
    """Sleep (M02 P13): base hours MINUS decision and cardio drain —
    gassed brains and gassed bodies wreck sleep — plus noise, clipped
    to the sane band. The one daily observable leaning on decision;
    R2's decision evidence. Skipped with its own rate."""
    rng = derive_rng(seed, ("obs", seed, day_index, "sleep-miss"))
    if rng.random() < config.DAILY_SENSOR_MISS_RATES["sleep"]:
        return None
    truth = (config.SLEEP_BASE_HOURS
             + config.SLEEP_DECISION_DRAIN_HOURS * decision_state
             + config.SLEEP_CARDIO_DRAIN_HOURS * cardio_state)
    return float(np.clip(
        noisy_reading(seed, ("obs", seed, day_index, "sleep"),
                      truth, bias=0.0, sigma=config.SENSOR_SIGMA["sleep"]),
        *config.SLEEP_BAND))


# --- the assembly (M02 P17's in-code twin; the runner wires files) ----

def observe_day(seed: int, athlete: Athlete, day: TrainingDay,
                hidden_state: np.ndarray) -> DayObs:
    """One day of observation. `hidden_state` is the END-of-day hidden
    vector (CHANNEL_NAMES order) — the truth the sensors read. Draw
    order across sensors is fixed and commented; every sensor owns its
    own rng path, so reordering this loop would NOT change any draw
    (that is the noise contract's payoff), but the order is still
    written down because reading order is documentation."""
    context = day_contexts(seed, day)
    rounds = []
    for i, round_ in enumerate(day.rounds):
        mix, tier = context[i]
        rounds.append(RoundObs(
            round_index=i,
            rpe=observe_rpe(seed, athlete, day.day_index, round_, i,
                            mix, tier),
            minutes=observe_minutes(seed, day.day_index, round_, i),
            observed_type=observe_type(seed, day.day_index, round_, i),
            position_mix=observe_positions(mix, tier),
            partner_tier=tier,
        ))
    return DayObs(
        day_index=day.day_index,
        rounds=tuple(rounds),
        soreness=observe_soreness(seed, athlete, day.day_index, day,
                                  float(hidden_state[config._index("connective")])),
        grip_test=observe_grip_test(seed, athlete, day.day_index,
                                    float(hidden_state[config._index("grip")])),
        sleep_hours=observe_sleep(seed, day.day_index,
                                  float(hidden_state[config._index("decision")]),
                                  float(hidden_state[config._index("cardiovascular")])),
    )


def observe_camp(athlete: Athlete, camp: Camp,
                 states_by_day: dict[int, np.ndarray]) -> tuple[DayObs, ...]:
    """Observe a whole camp. `states_by_day` maps day_index -> end-of-day
    hidden state (the hidden trace's per-day rows). Rest days observe as
    empty days (daily sensors still report — a rest-day soreness entry
    is real data: how the body felt recovering)."""
    return tuple(
        observe_day(athlete.master_seed, athlete, day, states_by_day[day.day_index])
        for day in camp.days)
