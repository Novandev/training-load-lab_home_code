#!/usr/bin/env py -3
"""[ASSIGNED TASK — M01 Prompt 22] The runner: the one front door from
seed to artifacts.

seed in -> athlete built -> camp generated (schedule + misses) ->
TWO files out plus a manifest, all into data/generated/:

hidden_trace.csv
    84 rows (one per camp day), four channel columns in CHANNEL_NAMES
    order, header `day,grip,connective,cardiovascular,decision`.
    Values formatted %.6f — fixed width, fixed precision, decided here,
    because float formatting drift is the classic replay killer. The
    hidden trace is the SIMULATOR'S OWN truth roll-out: state day 0
    starts at zeros (fresh), then step_day per day with the day's load
    deposits (the loads implied by the camp's surviving sessions — the
    truth-side schedule, not the observed log; the load model is:
    per surviving round, load = type load factor * minutes, summed per
    day. Type load factors, per type, frozen for M01: drilling 0.010,
    hardrolling 0.030, lightrolling 0.015, conditioning 0.020,
    strength 0.015 per minute).

sessions.csv
    The observed log, per day: day_index, then one row per surviving
    round (type,minutes) and one row per missed round with an explicit
    `missed` flag — the miss record distinguishable from a short day.
    Format: columns day,type,minutes,missed.

manifest.json
    sorted keys, git rev (of the built package), the seed, counts
    (training days, rest days, rounds scheduled, rounds missed), and
    the final hidden values. Sorted keys because a dict-ordering
    change between Python versions would otherwise break byte-identity
    for a reason that has nothing to do with the science.

The runner prints the output file SHA256 hashes when it finishes — that
habit starts today. Byte-identical replay from the same seed is
BENCHMARK threshold 3; tests/test_replay.py holds the gate.
"""

import sys


def main(seed: int) -> None:
    raise NotImplementedError("M01 Prompt 22 (the runner) is an assigned task")


if __name__ == "__main__":
    main(int(sys.argv[1]))
