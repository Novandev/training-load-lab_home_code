# CHANNELS.md — channel definitions and observability rulings

Replaces the old open-questions file. These are the working definitions
the simulator and estimator both build against. Rulings here are design
decisions, not benchmarks — the frozen pass/fail numbers live in
`BENCHMARK.md`.

## The four hidden channels

| channel | physics | decay timescale | observability |
|---|---|---|---|
| **Grip / isometric** | forearms, grippers, gi grips, isometric frames | hours | 10s grip test loads primarily here — the one clean channel |
| **Connective tissue** | tendons, joints, elbows/knees — cumulative microdamage | days | soreness MAP (by body part), not a scalar — pattern across body parts separates it from cardiovascular |
| **Cardiovascular** | aerobic/anaerobic system load | ~1 day, fast | round minutes × type mix; noisier — RPE contaminates it |
| **Decision load** | cognitive/fatigue-of-choice from live exchanges, chess-of-position | overnight, slow | wide prior, weakly observable — declared low-confidence unless partner-tier data earns otherwise |

## Standing rulings

1. **Semi-supervised by construction.** Round-type loadings are partly
   known (drilling loads tissue differently than rolling); this is a
   state-space model with structured priors, not blind deconvolution.
2. **Posterior variance flows downstream.** A flag derived from a
   low-certainty channel either says "low confidence" or stays
   silent. No confident language on weak channels.
3. **Missing data is an input, not an error.** Missed sessions and
   blank logs are handled by the filter's predict step, and the
   observability analysis runs per sensor-subset configuration
   (RPE-only / RPE+grip / RPE+grip+map). A channel that fails
   recovery in a config is declared UNOBSERVABLE in that config.
4. **One currency per channel.** No total-load scalar is treated as
   ground truth for any hidden state; ACWR/monotony/strain are
   baselines to beat, not channels.
5. **Exclusions live in BENCHMARK.md.** The UNOBSERVABLE exclusion
   rule and the frozen per-config declarations are preregistration
   rulings R1/R2 there — decided before any run, not after.
