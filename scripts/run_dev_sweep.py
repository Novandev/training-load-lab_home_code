#!/usr/bin/env py -3
"""[M05 Prompt 1] The dev sweep front door: seeds x configs ->
estimate files (hashed) -> diagnostics table -> baseline row in the
tuning log. THE BEFORE PICTURE: no hand-tweaks before it exists.

STAGED (per docs/diagnostics_design.md §4): the production producer
(the runner's artifacts, M01 P22) is an assigned task, so the sweep
ships with an INJECTABLE producer callable — pass `producer=` to run
for real machinery tests; production mode refuses loudly until the
runner lands.

producer(seed, config) -> (estimates (n_days, 4), truth (n_days, 4),
                           sds (n_days, 4))
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tll import config  # noqa: E402
from tll.diagnostics import (DiagnosticsRow, channel_diagnostics,  # noqa: E402
                             write_diagnostics_table)
from tll import tuning  # noqa: E402

DEV_SEEDS = range(1001, 1041)   # dev ONLY — benchmark/holdout are poison
CONFIGS = ("full", "rpe_grip", "rpe_only")


def _estimate_blob(estimates, sds) -> bytes:
    import numpy as np
    return json.dumps(
        {"estimates": np.asarray(estimates).tolist(),
         "sds": np.asarray(sds).tolist()}, sort_keys=True).encode("utf-8")


def run_sweep(seeds, configs, out_dir, log_path, producer=None) -> Path:
    if producer is None:
        raise NotImplementedError(
            "production producer (runner artifacts, M01 P22) is an "
            "assigned task — inject producer= for machinery runs")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[DiagnosticsRow] = []
    for seed in seeds:
        for cfg in configs:
            estimates, truth, sds = producer(seed, cfg)
            blob = _estimate_blob(estimates, sds)
            digest = hashlib.sha256(blob).hexdigest()
            est_path = out_dir / f"est_{cfg}_seed{seed}.json"
            est_path.write_bytes(blob)
            for d in channel_diagnostics(estimates, truth):
                rows.append(DiagnosticsRow(
                    seed=seed, config=cfg, channel=d["channel"],
                    correlation=d["correlation"], rmse=d["rmse"],
                    estimate_hash=digest))
    table_path = out_dir / "diagnostics_table.csv"
    write_diagnostics_table(rows, table_path)
    # the baseline row: timestamp, rev-ish note, "initial dev sweep",
    # aggregate numbers — the BEFORE picture
    mean_corr = sum(r.correlation for r in rows) / len(rows)
    tuning.append_row(log_path, [
        "BASELINE", "dev", "initial dev sweep",
        f"{len(rows)} rows", f"mean_corr={mean_corr:.4f}", "-"])
    return table_path


def main() -> None:
    raise NotImplementedError(
        "production sweep needs the runner (M01 P22) — see run_sweep")


if __name__ == "__main__":
    main()
