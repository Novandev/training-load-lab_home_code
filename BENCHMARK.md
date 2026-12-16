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
