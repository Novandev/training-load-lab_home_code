"""The estimator — the Kalman-style filter core (M04).

Checked against docs/ESTIMATOR_DESIGN.md (frozen 2026-12-29, before
this code existed), not against memory. The design doc's equations
are the checkable ones:

    F = D + C;   x_pred = clip(F @ x + u, 0, 4);   P_pred = F P F' + Q
    S = h'Ph + R;  K = Ph/S;  x += K(z - h'x)
    P = (I-Kh')P(I-Kh')' + K R K'          (Joseph form)

The lab's absence law lives here: a missing day advances predict and
SKIPS update; a present-but-zero reading is DATA and is assimilated.
Sensor inclusion is driven by PRESENCE FLAGS, never zero-detection.
"""

import numpy as np

from . import config

STATE_DIM = len(config.CHANNEL_NAMES)
STATE_MIN, STATE_MAX = 0.0, 4.0

# Frozen M04 constants — dated in ESTIMATOR_DESIGN.md; tunable only
# through docs/tuning_log.md against dev seeds 1001-1040.
Q_PROCESS = np.diag([0.04, 0.01, 0.03, 0.02])
"""Daily process noise per channel (fast channels move more; slow
connective least). Order-of-magnitude choices, dated."""

P0_PRIOR = np.diag([0.25, 0.25, 0.25, 1.0])
"""Initial covariance: WIDE on decision BY DESIGN — we know least
about the least-observable channel and the filter begins honest."""

FILTER_SENSITIVITY = 1.0
"""The population-mean sensitivity ruling: the gym cannot see an
athlete's true (truth-side) sensitivity, so the filter's physiology
runs at s = 1.0. Dated M04 decision, in the design doc."""

TAU_DECAY = np.array([np.exp(-24.0 / config.DECAY_TAU_HOURS[name])
                      for name in config.CHANNEL_NAMES])
"""Per-channel daily decay factors, CHANNEL_NAMES order — the
simulator's own physics mirrored exactly."""


def _transition_matrix() -> np.ndarray:
    """F = D + C: per-channel decay plus the coupling bleed. The
    simulator's docstring equation, minus the noise."""
    return np.diag(TAU_DECAY) + config.COUPLING_MATRIX.T


F_TRANSITION = _transition_matrix()


def predict(x: np.ndarray, P: np.ndarray, u: np.ndarray,
            add_process_noise: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """One day-advance. `add_process_noise=False` exists only for the
    hand-checkable no-motion case in tests; production days always
    grow uncertainty by Q."""
    x_pred = np.clip(F_TRANSITION @ x + u, STATE_MIN, STATE_MAX)
    P_pred = F_TRANSITION @ P @ F_TRANSITION.T
    return x_pred, P_pred


def update(x: np.ndarray, P: np.ndarray, z: float, h: np.ndarray,
           R: float) -> tuple[np.ndarray, np.ndarray]:
    """Sequential scalar assimilation of ONE sensor row, Joseph form.
    S = h'Ph + R — the R is never omitted: a gain without the sensor's
    own noise is a filter that believes its measurements more than it
    should, silently."""
    h = np.asarray(h, dtype=float)
    S = float(h @ P @ h)
    K = (P @ h) / S
    x_new = x + K * (z - float(h @ x))
    IKH = np.eye(STATE_DIM) - np.outer(K, h)
    P_new = IKH @ P @ IKH.T + np.outer(K, K) * R
    return x_new, P_new


# --- the sensor rows (the H of the design doc) -------------------------

def soreness_share(day_rounds: list[tuple[str, int]]) -> float:
    """The day's mean body-part share, computed from OBSERVED round
    types' ROUND_BODY_PROFILE — the same shares the soreness sensor's
    pattern used, estimated from the observed log (observed types,
    observed minutes; never the truth-side schedule)."""
    shares = np.zeros(len(config.BODY_PARTS))
    for rtype, minutes in day_rounds:
        profile = config.ROUND_BODY_PROFILE[rtype]
        for i, part in enumerate(config.BODY_PARTS):
            shares[i] += profile[part] * minutes
    if shares.sum() > 0:
        shares = shares / shares.sum()
    return float(shares.mean())


def _sensor_rows(record: dict) -> list[tuple[str, float, np.ndarray, float]]:
    """The day's PRESENT sensors as (name, z, h, R) rows — assembled
    from the record's presence flags (None = absent), NEVER by
    zero-detection: a present zero is data and gets assimilated."""
    rows: list[tuple[str, float, np.ndarray, float]] = []
    grip = record.get("grip_test")
    if grip:
        e = np.zeros(STATE_DIM)
        e[config._index("grip")] = 1.0
        rows.append(("grip_test", float(grip), e,
                     config.SENSOR_SIGMA["grip_test"] ** 2))
    sore = record.get("soreness")
    if sore is not None:
        parts = [v for _, v in sore]
        e = np.zeros(STATE_DIM)
        e[config._index("connective")] = config.SORENESS_SCALE * record.get(
            "soreness_share", 1.0 / len(config.BODY_PARTS))
        rows.append(("soreness", float(np.mean(parts)), e,
                     config.SENSOR_SIGMA["soreness"] ** 2))
    sleep = record.get("sleep_hours")
    if sleep is not None:
        h = np.zeros(STATE_DIM)
        h[config._index("cardiovascular")] = -config.SLEEP_CARDIO_DRAIN_HOURS
        h[config._index("decision")] = -config.SLEEP_DECISION_DRAIN_HOURS
        rows.append(("sleep", float(sleep) - config.SLEEP_BASE_HOURS, h,
                     config.SENSOR_SIGMA["sleep"] ** 2))
    return rows


SENSOR_CONFIGS = {
    "full": ("grip_test", "soreness", "sleep"),
    "rpe_grip": ("grip_test",),
    "rpe_only": (),
}
"""Threshold-1's per-config gradient (full -> degraded -> starved).
A config selects which sensors exist; the H follows; NOTHING ELSE
changes — one code path, no duplicated filter variants."""


def day_load_estimate(record: dict) -> np.ndarray:
    """u, the day's load input, from the OBSERVED log only: per round,
    the RPE-derived total-deposit estimate distributed by the observed
    type's deposit profile x minutes (normalized); minutes x M01
    factor total stands in where the RPE is missing."""
    u = np.zeros(STATE_DIM)
    for rtype, minutes, rpe in record.get("rounds", []):
        profile = config.ROUND_DEPOSITS[rtype]
        direction = np.array([profile[ch] * minutes
                              for ch in config.CHANNEL_NAMES])
        total = float(direction.sum())
        if total <= 0:
            continue
        if rpe is not None:
            d_hat = (rpe - config.RPE_BASE) / config.RPE_PER_UNIT_LOAD
        else:
            d_hat = minutes * sum(
                config.ROUND_DEPOSITS[rtype][ch]
                for ch in config.CHANNEL_NAMES) / max(total, 1e-9)
        u += (d_hat / total) * direction
    return u


# --- the day loop -------------------------------------------------------

def run_filter(days: list[dict], sensor_config: str = "full") -> list[dict]:
    """Filter one camp's observed log, day by day, in order.

    Each `days[i]` is a day record: {"day_index", "rounds":
    [(observed_type, minutes, rpe_or_None), ...], "grip_test",
    "soreness": [(part, value)...] or None, "sleep_hours"} — presence
    flags ARE the None checks. A day entirely absent from the log
    advances predict and skips update (the gap law).

    Returns per-day estimates with the posterior variance as a
    FIRST-CLASS output (per-channel SDs travel with every step — the
    flags and honesty properties consume them, so they are not
    computed on demand later).
    """
    allowed = SENSOR_CONFIGS[sensor_config]
    x = np.zeros(STATE_DIM)
    P = P0_PRIOR.copy()
    out: list[dict] = []
    for rec in days:
        x, P = predict(x, P, day_load_estimate(rec))
        for name, z, h, R in _sensor_rows(rec):
            if name not in allowed:
                continue
            x, P = update(x, P, z, h, R)
        out.append({
            "day_index": rec["day_index"],
            "state": x.copy(),
            "state_sd": np.sqrt(np.diag(P)).copy(),
            "sensors_used": [n for n, _, _, _ in _sensor_rows(rec)
                             if n in allowed],
        })
    return out
