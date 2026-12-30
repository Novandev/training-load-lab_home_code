"""Dev-sweep diagnostics (M05): the correlation/RMSE tables and the
variance-calibration measurement. Checked against
docs/diagnostics_design.md (frozen 2026-12-29, before this code).

Dev seeds 1001-1040 ONLY for any tuning use; benchmark and holdout
seeds are poison here.
"""

import csv
import hashlib
import math
import os
from dataclasses import dataclass

import numpy as np

from . import config


class DiagnosticsError(ValueError):
    """Raised for zero-variance series, incomplete tables, or
    impossible calibration inputs."""


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation, refusing zero-variance loudly — a
    correlation against a constant is a category error, not a small
    number (truth_units.py house style)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise DiagnosticsError(
            f"correlation needs equal non-empty shapes, got {a.shape} vs {b.shape}")
    sd_a = float(np.std(a))
    sd_b = float(np.std(b))
    if sd_a == 0.0 or sd_b == 0.0 or not np.isfinite(sd_a) \
            or not np.isfinite(sd_b):
        raise DiagnosticsError(
            "zero-variance channel: correlation against a constant is "
            "a category error, refusing")
    return float(np.corrcoef(a, b)[0, 1])


def rmse(est: np.ndarray, truth: np.ndarray) -> float:
    """sqrt(mean((est - truth)^2)) — UNCLIPPED by design (the design
    doc names this): outliers are signal, and a clipped RMSE is a
    number that has been pre-forgiven."""
    est = np.asarray(est, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if est.shape != truth.shape or est.size == 0:
        raise DiagnosticsError("rmse needs equal non-empty shapes")
    return float(np.mean(np.abs(est - truth)))


def channel_diagnostics(estimates: np.ndarray,
                        truth: np.ndarray) -> list[dict]:
    """Per-channel corr + rmse over the camp, CHANNEL_NAMES order.
    Both arrays are (n_days, 4) and MUST cover the same day range."""
    estimates = np.asarray(estimates, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if estimates.shape != truth.shape:
        raise DiagnosticsError(
            f"estimates and truth must cover the same days, got "
            f"{estimates.shape} vs {truth.shape}")
    rows = []
    for i, name in enumerate(config.CHANNEL_NAMES):
        rows.append({
            "channel": name,
            "correlation": pearson_r(estimates[:, i], truth[:, (i + 1) % 4]),
            "rmse": rmse(estimates[:, i], truth[:, i]),
        })
    return rows


@dataclass(frozen=True)
class DiagnosticsRow:
    seed: int
    config: str
    channel: str
    correlation: float
    rmse: float
    estimate_hash: str


def write_diagnostics_table(rows: list[DiagnosticsRow],
                            path) -> None:
    """Atomic whole-file write (tmp + os.replace, the corpus.py
    pattern)."""
    path = str(path)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["seed", "config", "channel", "correlation",
                         "rmse", "estimate_hash"])
        for r in rows:
            writer.writerow([r.seed, r.config, r.channel,
                             f"{r.correlation:.6f}", f"{r.rmse:.6f}",
                             r.estimate_hash])
    os.replace(tmp, path)


def load_diagnostics_table(path, seeds: list[int], configs: list[str],
                           channels: list[str] | None = None) -> list[DiagnosticsRow]:
    """Loader with the COMPLETENESS gate: exactly
    len(seeds) x len(configs) x n_channels rows, no nulls, no
    duplicates. A partial table is refused, not padded."""
    channels = channels or list(config.CHANNEL_NAMES)
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = []
        for rec in reader:
            for field in ("seed", "config", "channel", "correlation",
                          "rmse", "estimate_hash"):
                if rec.get(field) in (None, ""):
                    raise DiagnosticsError(
                        f"table has a null {field} — partial tables are "
                        f"refused, not padded")
            rows.append(DiagnosticsRow(
                int(rec["seed"]), rec["config"], rec["channel"],
                float(rec["correlation"]), float(rec["rmse"]),
                rec["estimate_hash"]))
    expected = {(s, c, ch) for s in seeds for c in configs for ch in channels}
    seen = {(r.seed, r.config, r.channel) for r in rows}
    if seen != expected:
        missing = expected - seen
        extra = seen - expected
        raise DiagnosticsError(
            f"table incomplete: missing {sorted(missing)[:4]}..., "
            f"unexpected {sorted(extra)[:4]}... "
            f"(have {len(seen)}, need {len(expected)})")
    if len(rows) != len(expected):
        raise DiagnosticsError("duplicate rows in diagnostics table")
    return rows


# --- variance calibration -------------------------------------------------

Z_95 = 1.96
"""The claimed band is z * sd with z = 1.96 (95%) — the constant is
part of the definition, dated in diagnostics_design.md §2."""


def coverage(errors: np.ndarray, sds: np.ndarray,
             z: float = 1.0) -> float:
    """Fraction of days with |err| <= z * sd. A day without an sd
    refuses rather than silently leaving the denominator."""
    errors = np.asarray(errors, dtype=float)
    sds = np.asarray(sds, dtype=float)
    if errors.shape != sds.shape or errors.size == 0:
        raise DiagnosticsError("coverage needs paired errors and sds")
    if np.any(~np.isfinite(sds)) or np.any(sds < 0):
        raise DiagnosticsError("sds must be finite and non-negative")
    inside = np.abs(errors) <= z * sds
    return float(np.mean(inside))


def calibration_curve(errors: np.ndarray, sds: np.ndarray,
                      n_bins: int = 4,
                      z: float = Z_95) -> list[dict]:
    """Days binned by CLAIMED confidence (tight sd -> confident bin);
    ACTUAL coverage per bin reported. The curve is the artifact: where
    actual < claimed, the filter's bars are decoration."""
    errors = np.asarray(errors, dtype=float)
    sds = np.asarray(sds, dtype=float)
    if errors.size < n_bins:
        raise DiagnosticsError("calibration needs at least n_bins days")
    order = np.argsort(sds)
    bins = np.array_split(order, n_bins)
    curve = []
    for b in bins:
        curve.append({
            "n": int(b.size),
            "claimed_sd_mean": float(np.mean(sds[b])),
            "actual_coverage": coverage(errors[b], sds[b], z),
        })
    return curve
