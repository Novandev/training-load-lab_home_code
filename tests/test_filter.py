"""Filter core tests — hand-computed to the digit, then behavior.

The predict/update hand cases are the tests that catch a transposed
matrix or a wrong sign before they can hide behind plausible output.
Numbers from docs/ESTIMATOR_DESIGN.md's frozen equations.
"""

import json
import math

import numpy as np
import pytest

from tll.filter import (F_TRANSITION, P0_PRIOR, Q_PROCESS, SENSOR_CONFIGS,
                        day_load_estimate, predict, run_filter, update,
                        _sensor_rows)


def e(name: str) -> np.ndarray:
    from tll import config
    v = np.zeros(len(config.CHANNEL_NAMES))
    v[config._index(name)] = 1.0
    return v


def test_predict_hand_case_one_step():
    """x = [0, 1, 0, 0], u = 0: connective decays exp(-24/96) =
    0.77880078...; grip and cardio each receive the 0.02 coupling
    bleed FROM connective (C[grip,connective], C[cardio,connective]).
    A transposed coupling sends the bleed back into connective
    itself and leaves grip/cardio untouched — this test sees that."""
    x = np.array([0.0, 1.0, 0.0, 0.0])
    P = P0_PRIOR.copy()
    x_pred, P_pred = predict(x, P, np.zeros(4))
    assert x_pred[1] == pytest.approx(math.exp(-24.0 / 96.0), abs=1e-9)
    from tll import config
    assert x_pred[0] == pytest.approx(
        config.COUPLING_MATRIX[config._index("grip"),
                               config._index("connective")], abs=1e-9)
    assert x_pred[2] == pytest.approx(
        config.COUPLING_MATRIX[config._index("cardiovascular"),
                               config._index("connective")], abs=1e-9)


def test_predict_grows_uncertainty_by_q():
    """From an UPDATED-sized P (below the F P F' + Q fixed point), a
    predict grows variance. (From the huge P0 prior the first predicts
    CONTRACT toward the fixed point — that is correct behavior, and
    the gap test below starts from the operating regime.)"""
    x = np.zeros(4)
    P = np.diag([0.01, 0.01, 0.01, 0.01])
    _, P_pred = predict(x, P, np.zeros(4))
    assert np.all(np.diag(P_pred) > np.diag(P))


def test_update_hand_case_gain_and_joseph():
    """Grip prior x=1, P_grip=1; z=3.0, R=0.01. S = 1 + 0.01 = 1.01;
    K = 1/1.01; x' = 1 + K*2; P' = (1-K)^2*1 + K^2*0.01. If the
    innovation variance drops the R, S = 1, K = 1, and x' = 3.0 —
    the filter believing its measurement exactly. This test sees
    that."""
    x = e("grip") * 1.0
    P = np.diag([1.0, 0.25, 0.25, 1.0])
    x_new, P_new = update(x, P, 3.0, e("grip"), 0.01)
    K = 1.0 / 1.01
    assert x_new[0] == pytest.approx(1.0 + K * 2.0, abs=1e-9)
    P_expected = (1 - K) ** 2 * 1.0 + K ** 2 * 0.01
    assert P_new[0, 0] == pytest.approx(P_expected, abs=1e-9)


def test_update_posterior_symmetric_and_pd():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4))
    P = A @ A.T + np.eye(4)
    x = rng.normal(size=4)
    x_new, P_new = update(x, P, 2.0, e("grip"), 0.05)
    assert np.allclose(P_new, P_new.T)
    assert np.all(np.linalg.eigvalsh(P_new) > 0)


def test_information_flows_a_clean_sensor_shrinks_variance():
    x = np.zeros(4)
    P = P0_PRIOR.copy()
    _, P_after = update(x, P, 1.5, e("grip"), 0.01)
    assert P_after[0, 0] < P[0, 0]


def test_update_one_channel_leaves_others_exactly():
    """A clean grip day does NOT shrink decision's variance: with a
    diagonal P, K is nonzero only in the grip component."""
    P = P0_PRIOR.copy()
    _, P_new = update(np.zeros(4), P, 2.0, e("grip"), 0.01)
    assert P_new[3, 3] == P[3, 3]
    assert P_new[1, 1] == P[1, 1]


def test_gap_advances_and_grows_variance_seven_steps():
    """A week-long blank-log stretch IN THE OPERATING REGIME (P
    warmed by an update first): predict advances seven times,
    variance grows EACH step, and the state drifts by honest decay —
    not stasis. The growth is the filter SAYING it is blind."""
    x = np.array([1.0, 1.0, 1.0, 1.0])
    # the operating regime: every channel's P sits BELOW its fixed
    # point (as it does after assimilated days) — from the wide prior
    # the first gap-predicts contract toward it, which is correct
    P = np.diag([0.01, 0.01, 0.01, 0.01])
    empty = {"day_index": 0, "rounds": [], "grip_test": None,
             "soreness": None, "sleep_hours": None}
    prev_sd = np.sqrt(np.diag(P))
    start_state = x.copy()
    for day in range(7):
        rec = dict(empty, day_index=day)
        x, P = predict(x, P, day_load_estimate(rec))
        sd = np.sqrt(np.diag(P))
        assert np.all(sd > prev_sd)  # growth every single step
        prev_sd = sd
    # the state's drift across the gap is honest decay, not stasis
    assert np.linalg.norm(x - start_state) > 0.1


def test_gap_variance_holds_flat_during_blanks():
    """Across a blank stretch the filter's confidence should HOLD:
    the last update's certainty is the best information we have, and
    carrying it forward flat is the stable behavior. (A growing SD
    across a gap would mean the estimate is drifting unanchored —
    uncertainty should only move when a measurement moves it.) The
    STATE may drift by decay; the SD itself should not."""
    days, _ = _make_log(40, gap_days=set(range(30, 37)))
    est = run_filter(days, "full")
    sds = [est[d]["state_sd"][0] for d in range(30, 37)]
    assert sds[0] == pytest.approx(sds[-1], abs=1e-9)
    assert all(sd == pytest.approx(sds[0], abs=1e-9) for sd in sds)


def test_present_zero_is_data_absent_is_not():
    """THE classic missing-data bug, with its own test: a present
    grip_test of 0.0 is assimilated (the state is pulled DOWN); an
    absent grip_test is not. Zero-detection cannot tell these apart;
    presence flags can."""
    rec_zero = {"day_index": 0, "rounds": [], "grip_test": 0.0,
                "soreness": None, "sleep_hours": None}
    rec_absent = {"day_index": 0, "rounds": [], "grip_test": None,
                  "soreness": None, "sleep_hours": None}
    rows_zero = _sensor_rows(rec_zero)
    rows_absent = _sensor_rows(rec_absent)
    assert [n for n, *_ in rows_zero] == ["grip_test"]
    assert rows_absent == []
    x0 = e("grip") * 2.0
    P = P0_PRIOR.copy()
    x_zero, _ = update(x0, P, 0.0, rows_zero[0][2], rows_zero[0][3])
    assert x_zero[0] < 2.0


def test_partial_log_assimilates_exactly_what_is_present():
    """RPE-free rest day with only grip + sleep present: exactly two
    rows, no soreness row, nothing invented."""
    rec = {"day_index": 3, "rounds": [], "grip_test": 1.2,
           "soreness": None, "sleep_hours": 6.1}
    names = [n for n, *_ in _sensor_rows(rec)]
    assert names == ["grip_test", "sleep"]


def test_priors_move_sensibly_on_first_update():
    x = np.zeros(4)
    P = P0_PRIOR.copy()
    rec = {"day_index": 0, "rounds": [], "grip_test": 1.0,
           "soreness": None, "sleep_hours": 7.5 - 1.4}
    x_new, P_new = update(x, P, *_sensor_rows(rec)[0][1:])
    assert 0.0 < x_new[0] <= 4.0
    # wide-prior decision shrinks when sleep (its only window) reports
    P_sleep = P
    x_s, P_s = update(x, P_sleep, *_sensor_rows(rec)[1][1:])
    assert P_s[3, 3] < P[3, 3]


def test_prior_is_derived_not_hand_tuned_per_run():
    """P0 is a module constant the run reads, not a per-run argument —
    replay-stable by construction (byte-identical double run)."""
    from tll.filter import run_filter as rf
    rec = {"day_index": 0, "rounds": [("conditioning", 15, 3.0)],
           "grip_test": 1.0, "soreness": None, "sleep_hours": None}

    def blob(run):
        return json.dumps(
            [{"d": e["day_index"], "s": list(map(float, e["state"])),
              "sd": list(map(float, e["state_sd"])),
              "u": e["sensors_used"]} for e in run], sort_keys=True)
    assert blob(rf([rec])) == blob(rf([rec]))


def _make_log(n_days: int, gap_days: set[int] = frozenset(),
              grip_noise: float = 0.0, seed: int = 3) -> tuple[
              list[dict], np.ndarray]:
    """A synthetic 60-day case the hand can check: every present day
    carries one observed round whose RPE implies a fixed deposit; the
    TRUTH advances with the SAME load input the filter estimates from
    that round (day_load_estimate) — so u is consistent by
    construction and any tracking error is the filter's, not a
    fixture artifact. Grip observes truth (+ noise) on present days;
    gaps advance blind."""
    rng = np.random.default_rng(seed)
    truth = np.zeros(4)
    days, truth_by_day = [], {}
    for d in range(n_days):
        gap = d in gap_days
        rec = {"day_index": d,
               "rounds": [] if gap else [("conditioning", 15, 3.0)],
               "grip_test": None, "soreness": None, "sleep_hours": None}
        truth = np.clip(F_TRANSITION @ truth + day_load_estimate(rec), 0, 4)
        truth_by_day[d] = truth.copy()
        if not gap:
            rec["grip_test"] = float(truth[0] + rng.normal(0, grip_noise))
        days.append(rec)
    return days, truth_by_day


def test_consistency_tracks_clean_days_reports_blindness_through_gaps():
    days, truth = _make_log(60, gap_days=set(range(30, 37)),
                            grip_noise=0.05)
    est = run_filter(days, "full")
    clean_err = [np.linalg.norm(est[d]["state"] - truth[d])
                 for d in range(10, 25)]
    assert np.mean(clean_err) < 0.5  # tracks on clean stretches
    gap_sds = [est[d]["state_sd"][0] for d in range(30, 37)]
    clean_sds = [est[d]["state_sd"][0] for d in range(10, 25)]
    assert np.mean(gap_sds) > np.mean(clean_sds)  # elevated variance in gaps


def test_sensor_configs_select_sensors_and_change_nothing_else():
    days, _ = _make_log(20, grip_noise=0.1)
    full = run_filter(days, "full")
    degraded = run_filter(days, "rpe_grip")
    starved = run_filter(days, "rpe_only")
    assert all(e["sensors_used"] == ["grip_test"] for e in degraded)
    assert all(e["sensors_used"] == [] for e in starved)
    assert any(e["sensors_used"] for e in full)
    # starved: no information ever arrives, so its grip uncertainty
    # stays ABOVE the full config's at the same day — humility out
    assert starved[10]["state_sd"][0] > full[10]["state_sd"][0]
    assert starved[19]["state_sd"][0] > full[19]["state_sd"][0]


def test_filter_replay_byte_identical_double_run():
    days, _ = _make_log(30, grip_noise=0.1)
    def blob():
        return json.dumps(
            [{"d": e["day_index"], "s": list(e["state"]),
              "sd": list(e["state_sd"]), "u": e["sensors_used"]}
             for e in run_filter(days, "full")], sort_keys=True)
    assert blob() == blob()


def test_variance_plumbing_is_first_class_every_step():
    days, _ = _make_log(10, grip_noise=0.1)
    est = run_filter(days, "full")
    assert len(est) == 10
    for e in est:
        assert len(e["state_sd"]) == 4  # per-channel, every step
        assert np.all(e["state_sd"] > 0)
