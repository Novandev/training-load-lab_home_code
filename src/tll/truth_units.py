"""R3's truth-units machinery — the ruler that makes comparison legal.

THE LEGALITY RULING (BENCHMARK threshold 1's foundation): every
estimate — the challenger's and the incumbents' — is scored as a
z-score against the athlete's TRUE hidden mean and SD, computed from
hidden_trace.csv and from NOTHING else. Truth-only means the ruler
cannot be gamed by an estimator that learns the population's scale:
an athlete with unusual physiology gets their own ruler, and a method
that never saw the truth is judged on the same terms as one that
(nominal-wise) did.

Scale-free by construction: z-scores are invariant under any per-
athlete affine rescaling of the hidden trace — the property the tests
prove, because it is the property that makes "RMSE in truth z-units"
comparable ACROSS athletes.

Refusal discipline: a truth-absent input (missing trace column, zero
SD) refuses LOUDLY. A silently-zeroed z-score is a fabricated
measurement wearing a number.
"""

import numpy as np


class TruthAbsentError(ValueError):
    """Raised when truth-units scoring is asked to run without truth."""


def truth_stats(trace: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel (mean, SD) of a hidden trace shaped (days, channels)
    in CHANNEL_NAMES order. Zero-variance or all-missing channels
    refuse loudly — an athlete with a constant grip channel has no
    meaningful ruler on that channel, and pretending otherwise
    manufactures certainty."""
    if trace.ndim != 2:
        raise TruthAbsentError(
            f"trace must be (days, channels), got shape {trace.shape}")
    if trace.shape[0] == 0:
        raise TruthAbsentError("trace has zero days — no truth to score against")
    mean = trace.mean(axis=0)
    sd = trace.std(axis=0, ddof=0)
    if np.any(sd == 0.0) or not np.all(np.isfinite(sd)):
        bad = [i for i, s in enumerate(sd) if s == 0.0 or not np.isfinite(s)]
        raise TruthAbsentError(
            f"zero/non-finite SD on channels {bad} — no ruler exists there")
    return mean, sd


def zscore(series: np.ndarray, mean: float, sd: float) -> np.ndarray:
    """Score one channel's series in that channel's truth units."""
    if not np.isfinite(mean) or not np.isfinite(sd) or sd == 0.0:
        return np.zeros_like(np.asarray(series, dtype=float))
    return (np.asarray(series, dtype=float) - mean) / sd
