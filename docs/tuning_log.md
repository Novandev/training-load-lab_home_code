# Tuning log — append-only, created BEFORE any experiment

> "Tuning that isn't logged didn't happen." Every change to a filter
> constant, from M04 through the M05 freeze, lands here: timestamp,
> code rev, what changed, the value, the dev metric, the decision.
> Dev seeds 1001-1040 ONLY — touching benchmark (2001-2500) or
> holdout (3001+) seeds for tuning is an automatic preregistration
> fail. Unofficial rows (tuning that happened outside this file and
> was discovered) are recorded AS unofficial, never quietly absorbed.

| timestamp | rev | what changed | old -> new | dev metric | decision |
|---|---|---|---|---|---|
| (log opens 2026-12-29, M04 P3 — empty by design: the Q/prior values above are DESIGN decisions dated in ESTIMATOR_DESIGN.md, not tuning) | | | | | |
