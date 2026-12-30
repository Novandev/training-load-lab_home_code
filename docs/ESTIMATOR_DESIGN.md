# ESTIMATOR_DESIGN.md — FROZEN 2026-12-29, BEFORE any filter code

The project's bet, written down before it is coded. The code is
checked against THIS document, not against memory. Amendments land as
dated additions at the bottom; anything else is a moved goalpost.

## State

x ∈ R⁴, CHANNEL_NAMES order (grip, connective, cardiovascular,
decision) — the SIMULATOR'S OWN state. Estimating the simulator's
state is what makes the benchmark's truth comparison legal
(BENCHMARK threshold 1). Units: the 0-4 hidden scale.

## Predict (the day-advance)

    F = D + C          (linear: per-channel decay D = diag(exp(-24/tau))
                        plus the coupling matrix C, sensitivity s = 1.0)
    x_pred = clip(F @ x + u, 0, 4)
    P_pred = F @ P @ F.T + Q

- The filter's physiology is the simulator's DOCSTRING equation
  (`x' = clip(x*exp(-24/tau) + s*(day_load + C@x))`) with the noise
  removed — same taus, same coupling structure, same clip. Any
  divergence between filter physics and simulator physics is a
  modeling choice recorded here, never an accident. (s = 1.0 ruling:
  the population-mean sensitivity; the gym cannot see an athlete's
  true sensitivity — that is a truth-side parameter.)
- u (the day's load input) is estimated from the OBSERVED LOG ONLY:
  per observed round, a total-deposit estimate
  d̂ = (rpe − RPE_BASE) / RPE_PER_UNIT_LOAD, distributed across
  channels by that round's observed-type deposit profile × minutes
  (normalized). If a round carries no RPE, its minutes × M01 factor
  total stands in. One load language: the filter eats the same
  deposit shape the truth side emits, estimated from observable
  quantities.
- The clip: applied to the mean; P passes through unclipped. This is
  a documented approximation (the state's Gaussian wanders slightly
  outside [0,4] under heavy noise; clipping the covariance is not
  defined and not attempted).

## Update (per present sensor, sequential scalar assimilation, Joseph form)

For each present sensor row h (unit-channel selectors or combos):

    S = h.T @ P @ h + R_i          (innovation variance WITH R — never omitted)
    K = P @ h / S
    x = x + K * (z - h.T @ x)
    P = (I - K h.T) P (I - K h.T).T + K R_i K.T   (Joseph — the plain
                                                    form can lose PD)

## The measurement rows (H), per sensor, with their sources

| sensor | z | h (row on state) | R | source |
|---|---|---|---|---|
| grip_test | the reading | e_grip | SENSOR_SIGMA[grip_test]² = 0.01 | M02 config |
| soreness | mean over reported parts | SORENESS_SCALE × (day's mean body-part share, computed from OBSERVED round types' ROUND_BODY_PROFILE) | SENSOR_SIGMA[soreness]² = 0.09 | M02 config; share from observed types (pattern = SCALE × conn × share) |
| sleep | sleep_hours − SLEEP_BASE_HOURS | −0.25·e_cardio − 0.35·e_decision (the drain coefficients) | SENSOR_SIGMA[sleep]² = 0.1225 | M02 config |
| RPE/minutes/types | — | (not a state sensor) — forms u, see Predict | — | M04 decision, dated |

RPE is deliberately NOT an H row: it measures the day's INPUT, not
the state. Routing it through u keeps H linear and keeps the filter a
filter. Consequence (accepted, documented): an RPE-only sensor config
has NO state observations — the filter runs on prior + physics, and
its posterior variance stays wide. That is the identifiability
behavior the sketch below requires, not a defect.

## Q (process noise), dated M04 constants

    Q = diag(0.04, 0.01, 0.03, 0.02)   (grip, connective, cardio, decision)

Fast channels (grip ~6h tau, cardio ~20h) get more daily process
noise; slow channels (connective ~96h) less. Order-of-magnitude
choices, dated here, tunable ONLY through the tuning log against dev
seeds 1001-1040 (M04/M05 standing rule; benchmark/holdout seeds are
poison for tuning).

## Priors, dated M04

    x0 = zeros    (a camp starts fresh — the simulator's own day-0 rule)
    P0 = diag(0.25, 0.25, 0.25, 1.0)

Decision's prior is WIDE BY DESIGN: we know least about the least
observable channel, and the filter should begin honest about that.

## Assumptions (the honest paragraph)

1. Linearity within a step: F is linear (decay + coupling); the only
   nonlinearity is the clip, handled by mean-projection (documented
   above, approximation accepted).
2. Gaussian noise: sensor noise is treated Gaussian with the M02
   sigmas even where the true generative noise is clipped or
   skewed (RPE's ceiling). Known mismatch, accepted for v1.
3. Present-zero is data, absent is not: sensor inclusion is driven by
   the record's PRESENCE FLAGS (M02 P14 semantics), never by
   zero-detection. The classic missing-data bug gets its own test.
4. Missing days: predict advances, update SKIPS. No manufactured
   observations, no interpolation — the lab's absence law at the
   filter's core. Variance grows through gaps; that growth is the
   filter SAYING it is blind.
5. Replay-determinism: the filter is a pure function of (observed
   log, config, priors). Byte-identical double-runs are a gate, not
   an aspiration.

## Identifiability sketch (Prompt 17, from the Day-2 information audit)

Structurally unresolvable channel-contradictions, and the required
behavior at each:

- RPE-only config: decision and connective carry NO state
  information. Behavior: posterior variance stays near-prior-wide,
  the estimate hugs physics-decay, and the flags (Day 10) read
  "starved". No confident nonsense.
- Decision under full sensors: decision reaches the filter only
  through sleep's weak drain row (−0.35, R = 0.1225). It is the
  least-informed channel; its variance shrinks slowest and never to
  the others' level. Expected, documented, and the calibration
  measurement (M05 P14) will quantify it.
- Grip is the clean channel: σ = 0.10, direct row. Its variance
  collapses fastest; a grip day does NOT shrink decision's variance
  (per-channel plumbing test).

## Amendment log

- (none yet — the review gate's rulings land here as dated entries)
