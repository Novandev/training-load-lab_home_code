# The Training-Load Lab

Combat-sports workload science as classical state-space estimation.
Developed against a fictional gym (Ironline MMA), Dec 2026.

## Ownership statement

This project is the author's own idea and own work. It is not for an
employer, client, third party, or competing AI company. It carries no NDA
and no confidential code.

## Scope statement

No AI/ML model work — nothing is trained. No security or offensive cyber
work. Nothing unlawful or against any lab's usage policy. All computation
is classical: a hand-written Kalman-style filter in numpy over a
simulator with known ground truth.

## Data statement

No real personal data, credentials, accounts, or live production systems.
Every athlete, gym, coach, and training history in the corpus is
fictional and invented for testing only.

## What it does

Three artifacts, one proof chain:

1. **The simulator** — 500 seeded athletes, 12-week camps, round level.
   Each athlete carries hidden fatigue states (grip/isometric,
   connective-tissue, cardiovascular, decision load) with their own
   recovery constants and cross-channel coupling. The simulator emits
   observables: per-round RPE, minutes, round type, position mix,
   partner tier, soreness by body part, a 10-second grip test, and
   sleep — all noisy, all miscalibrated per athlete.
2. **The estimator** — a Kalman-style filter written from scratch in
   numpy. It copes with missed sessions and missing logs, and exposes
   posterior variance so downstream flags know when they don't know.
3. **The benchmark** — thresholds frozen in `BENCHMARK.md` before any
   run: correlation with hidden fatigue ≥ 0.8 per channel, error lower
   than ACWR on most athletes, and byte-identical replay from the same
   seed. Baselines: ACWR, monotony, strain.

Later (post-benchmark): plain-word flag explanations, weight-cut and
fight-week handling, and a small FastAPI + Chart.js view.

## Layout

- `BENCHMARK.md` — the frozen thresholds and seed list. Committed
  before any estimator run.
- `CHANNELS.md` — the channel definitions and per-channel observability
  rulings.
- `src/tll/` — the package. Five modules, fixed at M01: `config.py`
  (the decisions file), `rng.py` (the determinism contract),
  `athlete.py` (the people), `camp.py` (the schedule), `simulator.py`
  (the physics).
- `tests/` — pytest suite, run on every step.
- `scripts/run_camp.py` — the one front door from seed to artifacts.
- `docs/` — the decision journal and milestone notes.
- `data/generated/` — runner artifacts; regenerable from seeds, never
  committed.
- `data/` — fictional athletes only.
