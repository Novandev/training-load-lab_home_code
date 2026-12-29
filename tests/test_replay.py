"""The gate, made permanent (M01 Prompts 23-24).

Replay is not a milestone event, it's an invariant. These tests run on
every pytest invocation from now on; if either ever fails, everything
stops until it's explained.
"""

import subprocess
import sys
import os
import hashlib

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(REPO_ROOT, "data", "generated")


def _run_runner(seed: int):
    """Run scripts/run_camp.py in-process (imported main) and return the
    artifact paths."""
    sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    import run_camp

    run_camp.main(seed)
    return {
        "hidden": os.path.join(OUT_DIR, "hidden_trace.csv"),
        "sessions": os.path.join(OUT_DIR, "sessions.csv"),
        "manifest": os.path.join(OUT_DIR, "manifest.json"),
    }


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def test_replay_double_run_byte_identical_in_process():
    paths_a = _run_runner(1001)
    hashes_a = {k: _sha256(p) for k, p in paths_a.items()}
    paths_b = _run_runner(1001)
    hashes_b = {k: _sha256(p) for k, p in paths_b.items()}
    assert hashes_a == hashes_b, (
        "double-run not byte-identical: "
        + "; ".join(f"{k}: {hashes_a[k][:16]} vs {hashes_b[k][:16]}" for k in hashes_a)
    )


def test_hidden_trace_format_frozen():
    paths = _run_runner(1001)
    with open(paths["hidden"], "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert len(lines) == 85, f"expected header + 84 rows, got {len(lines)} lines"
    assert lines[0] == "day,grip,connective,cardiovascular,decision"
    import re

    row = lines[1].split(",")
    assert len(row) == 5
    assert row[0] == "0"
    for cell in row[1:]:
        assert re.fullmatch(r"-?\d+\.\d{6}", cell), (
            f"hidden_trace values must be %.6f formatted, got {cell!r}"
        )


def test_manifest_is_sorted_keys_json():
    import json

    paths = _run_runner(1001)
    raw = open(paths["manifest"], "rb").read()
    payload = json.loads(raw)
    assert "seed" in payload and payload["seed"] == 1001
    # byte-level check: re-dumping with sort_keys must reproduce the file
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert raw == canonical, "manifest.json is not sorted-keys canonical JSON"
