# Baselines design — FROZEN 2026-12-29, before any results exist

This document pins the incumbents' exact definitions BEFORE any
baseline output or estimator comparison exists. A baseline whose
definition drifts after results exist is a moved goalpost; the
challenger's win has to happen against a FIXED incumbent or it is
not a win. Amendments happen as dated additions below, never silent
edits.

## Daily load (the one load language)

Daily load for day d = sum over OBSERVED (non-missed) rounds of
`minutes x TYPE_LOAD_FACTOR[type]`, factors exactly M01's frozen
table (drilling 0.010, hardrolling 0.030, lightrolling 0.015,
conditioning 0.020, strength 0.015 per minute). Missed rounds are
absent by construction; a rest day that appears in the log counts as
a present zero-load day. A day absent from the log is NOT present —
the present/absent distinction is the entire gap story.

## ACWR — coupled, rolling-average form

- acute = mean daily load over the trailing 7 days INCLUSIVE of d.
- chronic = mean daily load over the trailing 28 days INCLUSIVE of d,
  acute week inside it (coupled; Gabbett rolling-average).
- Presence floors: acute needs >= 3 of 7 present days; chronic needs
  >= 12 of 28. Below the floor: ACWR = None, presence counts
  reported alongside.
- chronic == 0 (a fully-rested window) rules ACWR None too — a ratio
  with a zero denominator is a number wearing confidence.
- Gap behavior: windows use present days only. NEVER interpolated,
  never carried forward. Part of the challenger's win is measured by
  how the incumbent FAILS at gaps; the failure must be real,
  visible, and characterized.

## Foster monotony — weekly

- Week = 7-day block, aligned to day_index // 7.
- monotony = mean daily load / SD daily load (SD, ddof=0) over
  PRESENT days of the week.
- ZERO-VARIANCE RULING: SD == 0 with >= 2 present days rules
  monotony = None and strain = None with flag `zero-variance`. Not
  inf, not a floor, not a silent default — a week where every day
  carried the same load is telling you something, and absence-as-data
  is this lab's standing answer.
- < 2 present days: monotony = None, strain = None, flag
  `insufficient`.

## Foster strain — weekly

- strain = monotony x total weekly load (total over present days).
- None whenever monotony is None, carrying the same flag.

## What the baselines do NOT do

They do not see the hidden trace, the athlete factory's parameters,
or any truth-side quantity. They read the observed log the way a gym
notebook would, and their failure modes at gaps are part of the
benchmark's evidence, not an embarrassment to be smoothed over.
