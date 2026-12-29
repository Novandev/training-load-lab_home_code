"""The engine, proved three ways (M01 Prompts 12-13).

Three tests, each catching a different way the engine can lie:
the hand check, the decay check, the saturation check — plus the
realism check that the timescales actually do their job.
"""

import numpy as np

from tll import config
from tll.athlete import build_athlete
from tll.simulator import STATE_MAX, step_day


def _neutral_athlete(sensitivity: float = 1.0):
    """An athlete with neutral biases and a known sensitivity, so the
    hand check depends only on the physics."""
    a = build_athlete(1001)
    object.__setattr__(a, "sensitivity", sensitivity)
    return a


def test_hand_check_one_step_against_paper_math():
    # x = ones, sensitivity 1.0, load 0.5 on every channel. Compute the
    # expected result straight from the step_day docstring equation,
    # channel by channel, and assert agreement to 1e-9.
    x = np.ones(4)
    day_load = np.full(4, 0.5)
    a = _neutral_athlete(1.0)

    i = {name: k for k, name in enumerate(config.CHANNEL_NAMES)}
    tau = config.DECAY_TAU_HOURS
    C = config.COUPLING_MATRIX
    expected = np.array([
        # x * exp(-24/tau) + sensitivity * (day_load + (C @ x)[channel])
        1.0 * np.exp(-24.0 / tau["grip"]) + 1.0 * (
            0.5 + 0.0 * 1 + C[i["grip"], i["connective"]] * 1
            + C[i["grip"], i["cardiovascular"]] * 1 + C[i["grip"], i["decision"]] * 1),
        1.0 * np.exp(-24.0 / tau["connective"]) + 1.0 * (
            0.5 + C[i["connective"], i["grip"]] * 1
            + C[i["connective"], i["cardiovascular"]] * 1 + C[i["connective"], i["decision"]] * 1),
        1.0 * np.exp(-24.0 / tau["cardiovascular"]) + 1.0 * (
            0.5 + C[i["cardiovascular"], i["grip"]] * 1 + C[i["cardiovascular"], i["connective"]] * 1
            + C[i["cardiovascular"], i["decision"]] * 1),
        1.0 * np.exp(-24.0 / tau["decision"]) + 1.0 * (
            0.5 + C[i["decision"], i["grip"]] * 1 + C[i["decision"], i["connective"]] * 1
            + C[i["decision"], i["cardiovascular"]] * 1),
    ])
    got = step_day(x, day_load, a)
    assert np.allclose(got, expected, atol=1e-9), (
        f"step_day disagrees with the docstring equation: got {got}, "
        f"expected {expected} — check the decay term, the coupling signs, "
        f"and the matrix orientation against the docstring"
    )


def test_decay_check_light_load_drives_toward_fresh():
    # A week of light load: every channel ends lower than it started,
    # decaying toward fresh. Fatigue accumulating under trivial load
    # means the decay term is wrong.
    a = _neutral_athlete(1.0)
    x = np.full(4, 3.0)
    light = np.full(4, 0.05)
    for _ in range(7):
        x = step_day(x, light, a)
    assert np.all(x < 1.0), f"fatigue did not decay under light load: {x}"
    assert np.all(x < 3.0)


def test_saturation_check_heavy_load_pins_without_drama():
    # Heavy load pins every channel at 4.0 without overflow, NaN, or
    # explosion — the clip is a floor AND a ceiling, and the coupling
    # bleed at saturation must not explode.
    a = _neutral_athlete(1.2)
    x = np.full(4, 0.0)
    heavy = np.full(4, 10.0)
    for _ in range(30):
        x = step_day(x, heavy, a)
    assert np.all(np.isfinite(x)), f"non-finite state at saturation: {x}"
    assert np.all(x <= STATE_MAX)
    assert np.all(x >= 0.0)
    assert np.all(x == STATE_MAX)


def _synthetic_load_history(days: int = 60) -> np.ndarray:
    """Six building weeks, one spike week, then a taper — shaped like
    training, and shaped so the fast/slow tau signatures can show."""
    rng = np.random.default_rng(2026)
    loads = []
    for d in range(days):
        week = d // 7
        if week <= 5:             # building weeks
            base = 0.5 + 0.05 * (week % 3)
        elif week == 6:           # the spike week (days 42-48)
            base = 1.5
        else:                     # taper (days 49-59)
            base = 0.05
        loads.append(np.full(4, base) * (1.0 + 0.1 * rng.normal()))
    return np.array(loads)


def test_realism_channels_do_different_jobs():
    # Grip (fast tau) tracks the spike and sheds fatigue fast during the
    # taper; connective (slow tau) accumulates over the whole block and
    # RETAINS its fatigue during the taper. If all four channels do the
    # same thing, the timescales aren't doing their job. Commit numbers,
    # not plots: per-channel peaks and retention fractions reported.
    history = _synthetic_load_history()
    a = _neutral_athlete(1.0)
    x = np.zeros(4)
    trace = []
    for d in range(len(history)):
        x = step_day(x, history[d], a)
        trace.append(x.copy())
    trace = np.array(trace)

    i = {name: k for k, name in enumerate(config.CHANNEL_NAMES)}
    peak_day = {name: int(trace[:, k].argmax()) for name, k in i.items()}
    peak_val = {name: float(trace[:, k].max()) for name, k in i.items()}

    spike_start, spike_end = 6 * 7, 6 * 7 + 6  # days 42..48
    assert spike_start <= peak_day["grip"] <= spike_end + 2, (
        f"grip peak day {peak_day['grip']} not riding the spike week "
        f"({spike_start}..{spike_end})"
    )

    # The retention signature, one week into the taper: grip has shed
    # nearly everything, connective still carries a real fraction of its
    # peak. Ratio must exceed 3x — that's the timescales doing their job.
    t_check = spike_end + 7  # day 55, one week into the taper
    grip_frac = float(trace[t_check, i["grip"]]) / peak_val["grip"]
    conn_frac = float(trace[t_check, i["connective"]]) / peak_val["connective"]
    assert conn_frac > 3.0 * max(grip_frac, 1e-9), (
        f"taper retention: connective {conn_frac:.4f} of peak vs grip "
        f"{grip_frac:.4f} of peak — fast and slow tau are not separating"
    )

    # Grip tracks contemporaneous load better than connective does
    # (connective integrates history; grip reads today).
    def corr(u, v):
        u = u - u.mean(); v = v - v.mean()
        return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum()))

    same_day = history.mean(axis=1)
    lag0_grip = corr(trace[:, i["grip"]], same_day)
    lag0_conn = corr(trace[:, i["connective"]], same_day)
    assert lag0_grip > lag0_conn, (
        f"grip should track contemporaneous load (r={lag0_grip:.3f}) "
        f"better than connective does (r={lag0_conn:.3f})"
    )
    print(f"peaks: {peak_val} | peak days: {peak_day} | "
          f"taper retention: grip {grip_frac:.4f}, connective {conn_frac:.4f}")
