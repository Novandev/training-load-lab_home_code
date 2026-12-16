# BENCHMARK.md — frozen before any estimator run

This file is the preregistration. It was committed before the estimator
was written. Nothing below changes after results exist; a failed
threshold is reported as a failure, not a re-tuned pass.

## Corpus

- 500 seeded athletes, each running a 12-week camp, generated at round
  level.
- Hidden states per athlete: grip/isometric fatigue, connective-tissue
  fatigue, cardiovascular fatigue, decision load — each with its own
  recovery constants and cross-channel coupling.
- Athletes are fictional. Seeds are fixed integers listed below; the
  same seed reproduces the same athlete byte-for-byte.

## Observables (all noisy, all miscalibrated per athlete)

- Per-round RPE, minutes, round type, position mix, partner tier
- Soreness by body part (daily)
- 10-second grip test (daily)
- Sleep (daily)

Missed sessions and missing logs occur by design; the estimator must
cope, not the corpus get cleaned.

## Frozen success thresholds

1. **Recovery**: correlation between the estimator's hidden-state
   estimate and the simulator's true hidden fatigue is **≥ 0.8 per
   channel**, computed per athlete and pooled across the corpus.
2. **Baseline beat**: the estimator's error is **lower than ACWR on
   most athletes** ("most" = > 50% of athletes, reported with the
   exact count; Wilson CIs on all rates).
3. **Replay**: running from the same seed gives **identical results**
   — byte-identical output files, not approximately equal.
4. **Observability**: the observability analysis names which channels
   can be separated under which sensor subsets, and the estimator
   refuses to claim a channel it can't see.

### Preregistration rulings (frozen — changing these after a run = fail)

**R1 — UNOBSERVABLE exclusion rule.** Threshold 1 applies per channel
*per sensor config*. A channel declared UNOBSERVABLE in a config is
excluded from threshold 1 *in that config only* — it is not scored
there, and its absence does not fail the benchmark. Every exclusion
must be listed in the table below **before the benchmark run**. A
channel excluded post hoc, i.e. after seeing results, is an automatic
fail of threshold 1 for the whole benchmark. Declaring a channel
OBSERVABLE and then failing 0.8 on it is also a fail — exclusion is
only available before the run.

**R2 — frozen observability declarations (full-sensor config: all
observables present).**

| channel | declaration in full-sensor config |
|---|---|
| grip / isometric | OBSERVABLE |
| connective tissue | OBSERVABLE |
| cardiovascular | OBSERVABLE |
| decision load | OBSERVABLE-WEAK — graded, threshold applies. Partner tier + position mix + sleep are present in this config; if it fails 0.8 here it fails. |

Under reduced configs (RPE-only, RPE+grip), decision load is declared
**UNOBSERVABLE** now, pre-run, and is excluded there per R1.

**R3 — baseline comparison units.** ACWR is a dimensionless ratio; the
hidden channels are not. All error comparisons (threshold 2) are made
in **truth z-units**: for each athlete and each channel, both the
estimator's series and the baseline's series (ACWR, monotony, strain)
are z-scored against the *true hidden channel's* per-athlete mean and
standard deviation over that athlete's camp — z(x) = (x − μ_true) /
σ_true — and error is RMSE between the z-scored baseline and the
z-scored truth versus RMSE between the z-scored estimate and the
z-scored truth. This rescaling is fixed, per-athlete, computed from
truth only (never from the estimator's own output), and applied
identically to every baseline.

## Baselines

ACWR (coupled, 7d/28d), Foster monotony, Foster strain. The baselines
run on the same corpus, same seeds, same missing-log conditions.

## Seed list

| purpose          | seeds                              |
|------------------|------------------------------------|
| development      | 1001–1040 (40 athletes for iteration) |
| benchmark corpus | 2001–2500 (the 500)                |
| holdout          | 3001–3100 (100 athletes, unseen until verdict) |

Replay check uses dev seed 1001 and benchmark seed 2001 explicitly.
