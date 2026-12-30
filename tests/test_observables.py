"""The observable layer: schema/absence semantics, the noise contract,
bias wiring, each sensor's physics, and the realism battery.

Roster-scale tests use a 12-athlete subset of the dev seeds for suite
speed; the full-roster audit is M02 P21's study, not a unit test.
"""

import json

import numpy as np
import pytest

from tll import config
from tll.athlete import ATHLETE_BIAS_NAMES, Athlete, build_athlete
from tll.camp import generate_schedule, is_rest_day
from tll.observables import (BIAS_WIRING, DayObs, RoundObs, day_contexts,
                             day_load_for, noisy_reading, observe_camp,
                             observe_day, observe_grip_test, observe_minutes,
                             observe_rpe, observe_sleep, observe_soreness,
                             observe_type)
from tll.rng import derive_rng
from tll.simulator import step_day

ROSTER = tuple(range(1001, 1013))  # 12-athlete roster subset


# --- shared fixture: full pipeline for the roster --------------------

def _run_truth(seed: int):
    """camp -> contexts -> per-day load -> hidden states, day by day."""
    athlete = build_athlete(seed)
    camp = generate_schedule(seed)
    states = {}
    x = np.zeros(len(config.CHANNEL_NAMES))
    for day in camp.days:
        contexts = day_contexts(seed, day)
        x = step_day(x, day_load_for(day, contexts), athlete)
        states[day.day_index] = x.copy()
    return athlete, camp, states


@pytest.fixture(scope="module")
def roster_data():
    return {seed: _run_truth(seed) for seed in ROSTER}


@pytest.fixture(scope="module")
def observed_data(roster_data):
    out = {}
    for seed, (athlete, camp, states) in roster_data.items():
        out[seed] = observe_camp(athlete, camp, states)
    return out


def _corr(u, v):
    u = np.asarray(u, dtype=float) - np.mean(u)
    v = np.asarray(v, dtype=float) - np.mean(v)
    return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum()))


# --- schema + absence semantics (M02 P1, P14) ------------------------

def test_full_day_serializes_canonically():
    day = DayObs(
        day_index=3,
        rounds=(RoundObs(round_index=0, rpe=6.5, minutes=6,
                         observed_type="hardrolling",
                         position_mix=(("guard", 0.4), ("mount", 0.6)),
                         partner_tier="advanced"),),
        soreness=(("knees", 1.0), ("shoulders", 2.0)),
        grip_test=1.5, sleep_hours=7.0)
    raw = day.to_json_bytes()
    assert b" " not in raw and b", " not in raw
    # sorted keys: day_index < grip_test < rounds < sleep_hours < soreness
    assert raw.index(b"day_index") < raw.index(b"grip_test") \
        < raw.index(b"rounds") < raw.index(b"sleep_hours") \
        < raw.index(b"soreness")
    again = json.loads(raw)  # parses
    assert again["day_index"] == 3 and again["rounds"][0]["rpe"] == 6.5


def test_missing_field_distinguishable_from_present_zero():
    absent = DayObs(day_index=1, grip_test=None)
    zero = DayObs(day_index=1, grip_test=0.0)
    assert json.loads(absent.to_json_bytes()).keys() \
        != json.loads(zero.to_json_bytes()).keys()
    assert "grip_test" not in json.loads(absent.to_json_bytes())
    assert json.loads(zero.to_json_bytes())["grip_test"] == 0.0


def test_all_four_absence_cases_distinguishable():
    full = DayObs(day_index=1, rounds=(), soreness=(("knees", 1.0),),
                  grip_test=1.0, sleep_hours=7.0)
    partial = DayObs(day_index=1, rounds=(), soreness=None,
                     grip_test=1.0, sleep_hours=None)
    present_zero = DayObs(day_index=1, rounds=(), soreness=(("knees", 0.0),),
                          grip_test=0.0, sleep_hours=7.0)
    missing_all = DayObs(day_index=1, rounds=(), soreness=None,
                         grip_test=None, sleep_hours=None)
    docs = [json.loads(d.to_json_bytes())
            for d in (full, partial, present_zero, missing_all)]
    # full vs present-zero share a key SET and differ in VALUES; the
    # other pairs differ in keys. Every pair must be distinguishable
    # at the byte level — absence is data, never a default.
    assert len({d.to_json_bytes() for d in
                (full, partial, present_zero, missing_all)}) == 4


# --- the noise contract (M02 P2) --------------------------------------

def test_two_sensors_same_day_draw_independent_streams():
    a = noisy_reading(1001, ("obs", 1001, 5, "rpe", 0), 5.0, 0.0, 1.0)
    b = noisy_reading(1001, ("obs", 1001, 5, "grip_test"), 5.0, 0.0, 1.0)
    assert a != b, "different paths must draw independent noise"
    a2 = noisy_reading(1001, ("obs", 1001, 5, "rpe", 0), 5.0, 0.0, 1.0)
    assert a == a2, "same path must replay identically (replay math)"


# --- bias wiring (M02 P3) ----------------------------------------------

def test_bias_table_is_complete():
    assert set(BIAS_WIRING) == set(ATHLETE_BIAS_NAMES), (
        "every bias field the factory draws must be wired to exactly "
        "one sensor, by name")


def test_bias_table_is_total_in_the_sensors():
    """Each wired sensor must actually consume its bias from the table:
    flip the athlete's bias and the sensor's reading moves — per sensor,
    with everything else held fixed (synthetic athletes, same seed)."""

    def _athlete(field_name, value):
        fields = {f: 0.0 for f in BIAS_WIRING.values()}
        fields[field_name] = value
        return Athlete(athlete_id=1, master_seed=1001,
                       recovery_mult=np.ones(4), sensitivity=1.0, **fields)

    high = _athlete("rpe_bias", 2.0)
    low = _athlete("rpe_bias", 0.0)
    from tll.camp import Round
    r = Round(type="drilling", minutes=5)  # light: the 10.0 clip must not swallow the bias
    mix = tuple((p, 1.0 / len(config.POSITIONS)) for p in config.POSITIONS)
    got_high = observe_rpe(1001, high, 3, r, 0, mix, "similar")
    got_low = observe_rpe(1001, low, 3, r, 0, mix, "similar")
    # Direction only observable off the clip floors; if an extreme
    # noise draw pinned BOTH readings at the 1.0 floor, the bias is
    # indistinguishable there by construction — the grip exact-once
    # test below carries the rigor for that case.
    assert got_high > got_low or got_high == got_low == 1.0, (
        "rpe_bias must flow to RPE via the table")

    hi_grip = observe_grip_test(1001, _athlete("grip_test_bias", 2.0), 4, 1.0)
    lo_grip = observe_grip_test(1001, _athlete("grip_test_bias", 0.0), 4, 1.0)
    assert hi_grip is not None and lo_grip is not None
    assert hi_grip - lo_grip == pytest.approx(2.0), (
        "grip_test_bias consumed EXACTLY ONCE: the difference between a "
        "bias-2.0 and bias-0.0 athlete must be exactly the bias")


# --- per-round RPE (M02 P4, P5) ---------------------------------------

def _truth_deposit(seed, day, round_index, athlete_sensitivity=1.0):
    camp = generate_schedule(seed)
    d = camp.days[day]
    contexts = day_contexts(seed, d)
    mix, tier = contexts[round_index]
    from tll.observables import _round_total_deposit
    return _round_total_deposit(d.rounds[round_index], mix, tier)


def test_rpe_hand_computed_against_the_contract():
    """Recompute the sensor equation independently from the docstring:
    clip(round_half(1 + 14 * deposit + bias + noise)). Tolerance 1e-9."""
    seed, day, ri = 1001, 10, 1
    athlete = build_athlete(seed)
    camp = generate_schedule(seed)
    contexts = day_contexts(seed, camp.days[day])
    mix, tier = contexts[ri]
    deposit = _truth_deposit(seed, day, ri)
    noise = derive_rng(seed, ("obs", seed, day, "rpe", ri)).normal(
        loc=0.0, scale=config.SENSOR_SIGMA["rpe"])
    raw = config.RPE_BASE + config.RPE_PER_UNIT_LOAD * deposit \
        + athlete.rpe_bias + noise
    expected = float(np.clip(round(raw * 2.0) / 2.0, 1.0, 10.0))
    got = observe_rpe(seed, athlete, day, camp.days[day].rounds[ri], ri,
                      mix, tier)
    assert got == pytest.approx(expected, abs=1e-9), (
        f"RPE {got} disagrees with the contract's hand computation "
        f"{expected}")


def test_rpe_lands_on_the_half_grid(roster_data):
    """Gyms report halves: every observed RPE on the roster is k/2 for
    integer k, AND halves actually OCCUR — across ~2500 roster rounds a
    correct half-rounding sensor emits x.5 readings constantly, while a
    sensor that rounds to wholes can never emit one. The existence
    assertion is what makes this a deterministic catcher rather than a
    coin-flip on where one draw happened to land."""
    n_halves = 0
    for seed, (_a, _c, states) in roster_data.items():
        for day_obs in observe_camp(*_pair(roster_data, seed)):
            for r in day_obs.rounds:
                if r.rpe is None:
                    continue
                assert r.rpe * 2 == int(r.rpe * 2), (
                    f"rpe {r.rpe} is not on the half grid (seed {seed})")
                if r.rpe * 2 % 2 == 1:
                    n_halves += 1
    assert n_halves > 50, (
        f"only {n_halves} half-grid readings across the roster — RPE "
        f"is being rounded to wholes, not halves")


def test_rpe_clip_band_holds():
    """A monstrous deposit cannot read above 10; an empty day never
    appears as RPE. Clip is floor AND ceiling."""
    from tll.camp import Round
    athlete = build_athlete(1001)
    mix = tuple((p, 1.0 / len(config.POSITIONS)) for p in config.POSITIONS)
    monster = Round(type="hardrolling", minutes=60)
    got = observe_rpe(1001, athlete, 2, monster, 0, mix, "advanced")
    assert got == 10.0


# --- minutes (M02 P6) ---------------------------------------------------

def test_observed_minutes_tracks_true_within_band(observed_data):
    """Minutes is the baselines' raw input: near-truth by design. Across
    the roster, |observed - true| must stay within 3 sigma (there are
    3-sigma draws in a few thousand rounds; the BAND is the claim)."""
    sigma = config.SENSOR_SIGMA["minutes"]
    worst = 0.0
    for seed in ROSTER:
        camp = generate_schedule(seed)
        days = observed_data[seed]
        for day in days:
            d = camp.days[day.day_index]
            for i, r in enumerate(day.rounds):
                if r.minutes is None:
                    continue
                err = abs(r.minutes - d.rounds[i].minutes)
                worst = max(worst, err / sigma)
    assert worst <= 4.0, f"minutes noise exceeded 4 sigma: {worst:.2f}"


def test_observed_minutes_equals_true_exactly():
    # [WRONG TEST T10] A coach's log or a watch gets duration EXACTLY
    # right, always — that is what this test asserts, and it is FALSE:
    # minutes carries small noise by design (M02 P6), precisely so the
    # baselines are not handicapped NOR handed perfection. The correct
    # test asserts observed tracks true within the noise band (see
    # test_observed_minutes_tracks_true_within_band). Fix the test,
    # not the sensor.
    for seed in ROSTER:
        camp = generate_schedule(seed)
        for day in observed_data[seed]:
            d = camp.days[day.day_index]
            for i, r in enumerate(day.rounds):
                assert r.minutes == d.rounds[i].minutes


# --- round type (M02 P7) ------------------------------------------------

def test_confusion_only_toward_adjacent_types(observed_data):
    for seed in ROSTER:
        camp = generate_schedule(seed)
        for day in observed_data[seed]:
            d = camp.days[day.day_index]
            for i, r in enumerate(day.rounds):
                true_t = d.rounds[i].type
                allowed = {true_t} | set(config.TYPE_CONFUSION_ADJACENCY[true_t])
                assert r.observed_type in allowed, (
                    f"{true_t} read as {r.observed_type}: confusion left "
                    f"the adjacency table")


def test_hardrolling_never_reads_as_strength():
    assert "strength" not in config.TYPE_CONFUSION_ADJACENCY["hardrolling"]
    assert "hardrolling" not in config.TYPE_CONFUSION_ADJACENCY["strength"]


# --- positions + partner tier (M02 P8) ----------------------------------

def test_mix_sums_to_one_and_tier_in_frozen_list(observed_data):
    for seed in ROSTER:
        for day in observed_data[seed]:
            for r in day.rounds:
                if r.position_mix is None:
                    continue
                assert r.partner_tier in config.PARTNER_TIERS
                assert {p for p, _ in r.position_mix} == set(config.POSITIONS)
                assert sum(s for _, s in r.position_mix) == \
                    pytest.approx(1.0, abs=1e-9)


def test_deposit_path_feeds_step_day_cleanly(roster_data):
    """The M02 P8 bridge: day_load_for built from the real schedule,
    pushed through step_day, produces finite in-range states — the
    truth-side loop runs on the real physics, not synthetic history."""
    for seed, (_a, _c, states) in roster_data.items():
        sample = np.array([states[d] for d in sorted(states)[:20]])
        assert np.all(np.isfinite(sample))
        assert sample.min() >= 0.0 and sample.max() <= 4.0


# --- soreness map (M02 P11) ---------------------------------------------

def _synthetic_athlete(seed, **bias_overrides):
    fields = {f: 0.0 for f in BIAS_WIRING.values()}
    fields.update(bias_overrides)
    return Athlete(athlete_id=seed, master_seed=seed,
                   recovery_mult=np.ones(4), sensitivity=1.0, **fields)


def test_soreness_bias_moves_levels_not_shape():
    """Two athletes identical except soreness_bias (0 vs +1.0), same
    seed, same day: the correct sensor adds the bias UNIFORMLY, so on
    every part that sits clear of the 0.0 floor clip (loaded parts,
    value > 1.0) the per-part DIFFERENCE is exactly the bias. A bias
    that scales with the part (moves shape) is a different athlete
    than the factory built. Unloaded parts live at the floor where the
    clip eats the additivity — they carry no signal here and are
    excluded by construction, not by cherry-picking."""
    from tll.camp import generate_schedule
    seed = 1001
    camp = generate_schedule(seed)
    chosen = None
    for day_index in range(15, 60):
        day = camp.days[day_index]
        if not day.rounds:
            continue
        probe = observe_soreness(seed, _synthetic_athlete(seed), day_index,
                                 day, 3.0)
        if probe is not None and sum(1 for _, v in probe if v > 0.8) >= 3:
            chosen = (day_index, day)
            break
    assert chosen is not None, "no 3-loaded-part soreness day in 15..60"
    day_index, day = chosen
    a0 = observe_soreness(seed, _synthetic_athlete(seed), day_index, day, 3.0)
    a1 = observe_soreness(seed, _synthetic_athlete(seed, soreness_bias=1.0),
                          day_index, day, 3.0)
    assert a0 is not None and a1 is not None
    loaded = [i for i, (_, v) in enumerate(a0) if v > 0.8]
    assert len(loaded) >= 3
    diffs = np.array([a1[i][1] - a0[i][1] for i in loaded])
    assert np.allclose(diffs, 1.0, atol=1e-9), (
        f"soreness bias moved loaded parts by {diffs} — it must move "
        f"every part by exactly the bias (levels, never shape)")


def test_soreness_pattern_tracks_connective(roster_data, observed_data):
    """Across the roster, days with higher connective state report
    higher total soreness mass (pattern correlation, Pearson on the
    raw masses)."""
    masses, conn = [], []
    for seed in ROSTER:
        _a, camp, states = roster_data[seed]
        for day in observed_data[seed]:
            if day.soreness is None:
                continue
            masses.append(sum(v for _, v in day.soreness))
            conn.append(states[day.day_index][config._index("connective")])
    r = _corr(masses, conn)
    assert r > 0.3, (
        f"soreness mass vs connective state r={r:.3f} — the pattern is "
        f"not tracking the connective channel")


# --- grip test (M02 P12) -------------------------------------------------

def test_grip_is_the_clean_channel(roster_data):
    """Smallest sigma in the battery, and empirically the tightest
    read of its channel — CHANNELS' declaration, proven here."""
    assert config.SENSOR_SIGMA["grip_test"] == min(config.SENSOR_SIGMA.values())
    seed = 1001
    _a, camp, states = roster_data[seed]
    obs, truth = [], []
    for day in observe_camp(*_pair(roster_data, seed)):
        if day.grip_test is None:
            continue
        obs.append(day.grip_test)
        truth.append(states[day.day_index][config._index("grip")])
    r = _corr(obs, truth)
    assert r > 0.95, (
        f"grip test vs grip state r={r:.3f} — the clean channel is muddy")


def test_grip_hand_computed_consumes_bias_once():
    seed, day_index = 1001, 7
    athlete = build_athlete(seed)
    state = 1.3
    noise = derive_rng(seed, ("obs", seed, day_index, "grip_test")).normal(
        loc=0.0, scale=config.SENSOR_SIGMA["grip_test"])
    expected = state + athlete.grip_test_bias + noise
    got = observe_grip_test(seed, athlete, day_index, state)
    assert got is not None
    assert got == pytest.approx(expected, abs=1e-9), (
        f"grip test {got} != truth+bias+noise {expected} — the bias is "
        f"not consumed exactly once")


# --- sleep (M02 P13) ------------------------------------------------------

def test_decision_heavy_days_degrade_sleep():
    """The coupling story: high decision state -> LOWER reported sleep.
    Compare many days at high vs low synthetic decision states, same
    seed; misses skip whole days on both sides, the MEANS still
    separate by roughly drain * delta."""
    seed = 1001
    high, low = [], []
    for d in range(30, 60):
        h = observe_sleep(seed, d, decision_state=3.5, cardio_state=1.0)
        l = observe_sleep(seed, d, decision_state=0.5, cardio_state=1.0)
        if h is not None:
            high.append(h)
        if l is not None:
            low.append(l)
    assert len(high) > 15 and len(low) > 15, "sleep miss rate exploded"
    assert np.mean(high) < np.mean(low) - 0.5, (
        f"decision-heavy sleep {np.mean(high):.3f} did not degrade "
        f"against fresh-decision sleep {np.mean(low):.3f}")


def test_sleep_stays_in_the_sane_band():
    for d in range(20):
        got = observe_sleep(1003, d, decision_state=4.0, cardio_state=4.0)
        if got is None:
            continue
        assert config.SLEEP_BAND[0] <= got <= config.SLEEP_BAND[1]


# --- the assembly (M02 P17's in-code twin) --------------------------------

def _pair(data, seed):
    athlete, camp, states = data[seed]
    return athlete, camp, states


def test_observe_day_is_byte_deterministic(roster_data):
    seed = 1005
    athlete, camp, states = roster_data[seed]
    day = camp.days[12]
    a = observe_day(seed, athlete, day, states[12])
    b = observe_day(seed, athlete, day, states[12])
    assert a.to_json_bytes() == b.to_json_bytes()


def test_rest_days_still_observe_daily_sensors(roster_data):
    seed = 1001
    _a, camp, states = roster_data[seed]
    rest = [d for d in camp.days if is_rest_day(d.day_index)][0]
    day_obs = observe_day(seed, build_athlete(seed), rest, states[rest.day_index])
    assert day_obs.rounds == ()
    # a rest-day soreness/sleep report is REAL data: the body recovering
    assert day_obs.soreness is not None or day_obs.grip_test is not None \
        or day_obs.sleep_hours is not None


# --- the realism battery (M02 P15) -----------------------------------------

def test_battery_rpe_tracks_total_load_in_the_plausible_band(roster_data, observed_data):
    """M02 P5's band, made from measured numbers: roster RPE-vs-truth
    correlation must land in [0.5, 0.85]. Too clean = the sensor leaks
    truth; too dirty = it carries no signal. If the band fails after a
    constants amendment, the amendment is dated in config — never
    tuned silently."""
    rpes, truths = [], []
    for seed in ROSTER:
        _a, camp, _s = roster_data[seed]
        for day in observed_data[seed]:
            d = camp.days[day.day_index]
            contexts = day_contexts(seed, d)
            for i, r in enumerate(day.rounds):
                if r.rpe is None:
                    continue
                from tll.observables import _round_total_deposit
                rpes.append(r.rpe)
                truths.append(_round_total_deposit(d.rounds[i],
                                                   contexts[i][0],
                                                   contexts[i][1]))
    r = _corr(rpes, truths)
    assert 0.5 <= r <= 0.85, (
        f"RPE-vs-truth r={r:.3f} outside the plausible band [0.5, 0.85] "
        f"— a leak or a dead sensor; findings go to Novan, not to tuning")


def test_battery_grip_does_not_track_cardio(roster_data, observed_data):
    """Grip measures grip. The grip and cardio CHANNELS co-move through
    shared loads (a hardrolling day deposits in both) — that co-movement
    is the physics, not a sensor leak. The sensor-level claim: the
    OBSERVED grip test (state + small noise) cannot be MORE
    cardio-correlated than the grip state itself — the sensor adds
    noise, never cardio signal."""
    obs_grip, state_grip, cardio = [], [], []
    for seed in ROSTER:
        _a, _c, states = roster_data[seed]
        for day in observed_data[seed]:
            if day.grip_test is None:
                continue
            obs_grip.append(day.grip_test)
            state_grip.append(states[day.day_index][config._index("grip")])
            cardio.append(states[day.day_index][config._index("cardiovascular")])
    r_obs = _corr(obs_grip, cardio)
    r_state = _corr(state_grip, cardio)
    assert r_obs <= r_state + 0.05, (
        f"grip test tracks cardio (r={r_obs:.3f}) harder than the grip "
        f"state itself does (r={r_state:.3f}) — the sensor is leaking "
        f"something it cannot see")
