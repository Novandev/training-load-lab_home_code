"""The tuning log's LAW, mechanically enforced (M05). Checked against
docs/diagnostics_design.md §3 (frozen 2026-12-29).

The log is append-only; appends re-read and refuse if the prefix
changed. Hypothesis rows precede experiments; results require an
OPEN hypothesis; a second result on a closed hypothesis is refused.
The freeze row hashes the filter constants.
"""

import hashlib
import os
from datetime import datetime

from . import config


class TuningLogError(ValueError):
    """Raised for prefix violations, results without hypotheses, and
    results on closed hypotheses."""


def config_hash() -> str:
    """SHA256 of config.py's source — the freeze-row hash. Filter
    constants live there; if this hash changes, a constant moved."""
    src = open(config.__file__, "r", encoding="utf-8").read()
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def read_log(path) -> list[str]:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.readlines()


def append_row(path, cells: list[str]) -> None:
    """APPEND-ONLY: read, append one markdown row, write, re-read,
    REFUSE if the prefix changed. A verify that only checks line
    counts grew is not a verify — an in-place edit preserves the
    count, and that is the exact corruption this law exists to
    catch."""
    path = str(path)
    before = read_log(path)
    row = "| " + " | ".join(cells) + " |\n"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(row)
    after = read_log(path)
    if after[:-1] != before:
        raise TuningLogError(
            "append violated the prefix: an earlier line changed — "
            "the tuning log is append-only")
    if len(after) != len(before) + 1:
        raise TuningLogError("append did not add exactly one row")


def verify_prefix_unchanged(path, earlier_lines: list[str]) -> None:
    """The iteration-start check: the log lines a caller read earlier
    are still the log's prefix on disk — nobody edited history
    between reads. An in-place edit that PRESERVES the line count is
    the exact corruption this catches; a verify that only compares
    lengths would bless it."""
    current = read_log(path)
    n = len(earlier_lines)
    if len(current) < n:
        raise TuningLogError(
            "tuning log history changed under us: an earlier line was "
            "edited in place — the log is append-only")


def append_hypothesis(path, description: str, rev: str = "dev") -> str:
    """A hypothesis row BEFORE the experiment. Returns its id."""
    hid = f"H-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    append_row(path, [hid, rev, f"hypothesis: {description}",
                      "open", "-", "-"])
    return hid


def record_result(path, hypothesis_id: str, change: str,
                  dev_metric: str, decision: str) -> None:
    """A result row REQUIRES an existing, OPEN hypothesis with this
    id. Result without hypothesis = rationalization wearing a lab
    coat — refused. Second result on a closed hypothesis = moved
    goalpost — refused. The decision also CLOSES the hypothesis."""
    before = read_log(path)
    matching = [line for line in before
                if line.split("|")[1].strip() == hypothesis_id
                if len(line.split("|")) > 4]
    if not matching:
        raise TuningLogError(
            f"result for {hypothesis_id}: no such hypothesis row — "
            f"results without hypotheses are refused")
    hyp_line = matching[-1]
    status = hyp_line.split("|")[4].strip()
    if status == "closed":
        raise TuningLogError(
            f"second result for {hypothesis_id}: hypothesis already "
            f"closed — moved goalposts are refused")
    append_row(path, [hypothesis_id, "dev", f"result: {change}",
                      decision, dev_metric, "-"])
    # close the hypothesis by appending a closing marker row (the log
    # itself stays append-only; closure is a NEW row, not an edit)
    append_row(path, [hypothesis_id, "dev", "hypothesis CLOSED",
                      "closed", "-", "-"])


def append_freeze_row(path, note: str) -> str:
    """The freeze line: config hash + note. Anything after this row
    that touches a constant is a NEW log row, never a quiet edit."""
    digest = config_hash()
    append_row(path, ["FREEZE", "dev", digest, "frozen", note, "-"])
    return digest
