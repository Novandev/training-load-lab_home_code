# Decision journal

One line per design decision: decision, why, alternatives rejected.
Cheap tonight, one line at a time; gold at the Day-8 debrief when
"why did we do it this way" needs an answer that isn't anybody's
guess. Every milestone adds its lines.

Format: `- YYYY-MM-DD | decision | why | rejected alternative`

## M01 (Day 1)

<!-- [DOC-ASSIGN: assistant] Journal every design decision from today.
One line each. Exemplar of the required shape: -->

- 2026-12-21 | `ROUNDS_PER_TRAINING_DAY = 3` fixed for every training day | a per-day draw of round counts would need its own distribution ruling before any results exist, and the milestone froze none | rejected: drawing the count (unruled distribution = tuning surface)

Decisions still to journal (not exhaustive): channel list frozen as a
constant, the four tau values, the coupling entries and their stories,
blake2b over built-in hash for rng paths, the fixed draw order in
build_athlete and generate_schedule, the rest-day pattern, the
Beta(2,18) miss shape, the %.6f trace format, the sorted-keys manifest.
