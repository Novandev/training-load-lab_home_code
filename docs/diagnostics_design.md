# DIAGNOSTICS_DESIGN.md — FROZEN 2026-12-29, BEFORE any diagnostics code

Day 5 (M05): "it runs" becomes "it works, and we know where it
doesn't." This doc is the checkable set; the day's code is checked
against THIS, not against memory. Standing rule in force: all
estimator work against DEV seeds 1001-1040 ONLY; benchmark (2001-2500)
and holdout (3001+) are poison for tuning. Every tuning decision
lands in docs/tuning_log.md.

## 1. The diagnostics tables (one committed artifact, not a stdout scroll)

Per athlete seed, per sensor config, per channel, ONE row:

    seed | config | channel | correlation | rmse | estimate_hash

- **correlation** is Pearson r between the filter's per-day estimate
  and the simulator's hidden trace, over the days the athlete's camp
  covers. Affine-invariant by definition — a test asserts it. A
  zero-variance series (filter or truth constant) refuses loudly:
  a correlation against a constant is not a small number, it is a
  category error, and truth_units.py already established the house
  style for refusing it.
- **rmse** is sqrt(mean((est - truth)^2)) — UNCLIPPED. Outliers are
  signal, not noise to be tidied; a clipped RMSE is a number that
  has been pre-forgiven.
- **estimate_hash** is the SHA256 of the estimate file the numbers
  were computed from, so any number in any later document traces
  back to the exact run that produced it.
- The table is written atomically (whole-file rewrite via tmp +
  replace, the corpus.py pattern), and its loader enforces
  COMPLETENESS: n_seeds x n_configs x n_channels rows, no nulls, no
  duplicates. A partial table is refused, not padded.

## 2. Variance calibration (the measurement, not the assumption)

Where the filter says 90% confident it should be right about 90% of
the time. Measured as COVERAGE: the fraction of days where the
absolute error sits inside the claimed band

    |est - truth| <= z * state_sd,   z = 1.96 (95%)

per channel, per config. The calibration curve bins days by CLAIMED
confidence and reports ACTUAL coverage per bin — stored alongside the
correlation tables as a first-class artifact. A filter whose bars are
decoration produces flags that lie; downstream honesty inherits the
rot, so this is measured on Day 5, not assumed.

The band uses 1.96 x sd. A 1-sigma band would be a different claim
(68%) — the constant is part of the definition, dated here.

## 3. The tuning loop's law, enforced mechanically

- The tuning log is APPEND-ONLY. The append operation reads the
  existing file, appends, writes, re-reads, and REFUSES if the
  prefix changed. A verify that only checks the line COUNT grew is
  not a verify — an in-place edit of an earlier row preserves the
  count and is the exact corruption the law exists to catch. (This
  is a testable property, and it gets its own test.)
- Hypothesis rows precede experiments: a result row REQUIRES an
  existing hypothesis row with status open. A result without a
  hypothesis is a rationalization wearing a lab coat — refused.
  A second result on a closed hypothesis is a moved goalpost —
  refused.
- ONE CHANGE PER ITERATION (process law, not code): the log records
  what changed, old -> new, the dev metric, keep/revert on the
  pre-stated metric.
- The day's frozen state: the final filter constants hashed
  (config_hash, the corpus.py hash), recorded in a freeze row.
  Anything after the freeze row that touches a constant is a NEW
  log row, never a quiet edit.

## 4. The dev sweep (staged)

scripts/run_dev_sweep.py is the front door: seeds x configs ->
estimates written with hashes -> diagnostics table -> baseline row
appended to the tuning log (timestamp, rev, "initial dev sweep",
aggregate numbers). The production producer (the runner's artifacts)
is an ASSIGNED task (M01 P22); until it lands, the sweep ships with
an injectable producer callable and its tests run synthetic
producers — the machinery is real, the data source is staged. The
baseline is the BEFORE picture: no hand-tweaks fire before it exists.

## Assumptions (the honest paragraph)

1. Correlation is computed per channel over the full camp length;
   days the log misses entirely are days the FILTER also predicts —
   both series cover the same day range, or the row refuses.
2. Coverage needs a sd per day (first-class since Day 4); days
   without one refuse rather than silently dropping out of the
   denominator.
3. Tables and logs are the artifacts of record — anything that
   exists only in a terminal scroll does not exist.
4. The sweep is deterministic given (seeds, configs, producer):
   byte-identical double runs, the standing gate.

## Amendment log

- (none yet — dated entries only)
