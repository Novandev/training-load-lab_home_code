# The Armada Training-Load Lab

Combat-sports workload science as executable math. Built by Novan Adams & ΔW
(Archie), Dec 2026 — a shared paid-coding project for the Alignerr platform.

## Ownership statement

This project is Novan Adams' own idea and his own work. It is not for an
employer, client, third party, or competing AI company. It carries no NDA and
no confidential code.

## Scope statement

No AI/ML model work. No security or offensive cyber work. Nothing unlawful or
against any lab's usage policy. All computation is classical: rolling windows,
ratios, thresholds, flags, plots.

## Data statement

No real personal data, credentials, accounts, or live production systems.
Every athlete in the corpus is fictional. Names, numbers, and training
histories are invented for testing only.

## What it does

- Ingests fictional training sessions (date, discipline, duration, session-RPE).
- Computes rolling acute (7d) and chronic (28d) loads; ACWR with coupled and
  rolling-average formulations.
- Monotony and strain (Foster-style), weekly totals per discipline.
- Spike / red-zone flagging against coach-set thresholds.
- A small local dashboard for eyeballing athlete timelines.

## Division of labor

- **Novan**: domain rules (what counts as a spike, which thresholds, what a
  coach would actually do), spec ownership, output validation ("no coach would
  bench a guy over this"), final UI read.
- **ΔW**: implementation, tests, fixtures (fictional athletes), dashboard.

## Layout

- `QUESTIONS_FOR_NOVAN.md` — the domain decisions only he can make. Start here.
- `src/` — implementation lands here.
- `data/` — fictional athletes only.
