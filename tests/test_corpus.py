"""Corpus machinery tests — ledger honesty, guard, resume, replay.

The synthetic producer stands in for the runner (M01 P22, assigned):
deterministic per-seed artifacts, two files, so this layer's proofs
never depend on the artifact format it indexes.
"""

import json

import pytest

from tll.corpus import (HoldoutGuardError, LedgerMismatchError,
                       athlete_dir, build_corpus, config_hash,
                       load_ledger, totals_reconcile)


def synthetic_producer(seed: int, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = out_dir / "hidden_trace.csv"
    sessions = out_dir / "sessions.csv"
    trace.write_text(
        f"day,grip,connective,cardiovascular,decision\n"
        + "".join(f"{d},{seed + d}.{d % 10},{seed * 2 + d}.{d % 7},"
                  f"{seed + 2 * d}.{d % 5},{seed + d}.{d % 3}\n"
                  for d in range(84)),
        encoding="utf-8")
    sessions.write_text(
        "day,type,minutes,missed\n"
        + "".join(f"{d},drilling,10,False\n" for d in range(60)),
        encoding="utf-8")
    return (["athlete_%05d/hidden_trace.csv" % seed,
             "athlete_%05d/sessions.csv" % seed],
            {"days": 84, "rounds": 60})


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    ledger = root / "ledger.jsonl"
    manifest = root / "manifest.json"
    stats = build_corpus(range(2001, 2006), root, synthetic_producer,
                         ledger_path=ledger, manifest_path=manifest,
                         log=lambda *_: None)
    return root, ledger, manifest, stats


def test_ledger_rows_are_seed_sorted_and_hashed(corpus):
    root, ledger, _, _ = corpus
    rows = load_ledger(ledger)
    assert [r.seed for r in rows] == list(range(2001, 2006))
    for r in rows:
        assert r.params_hash == config_hash()
        for name, digest in r.artifacts.items():
            assert len(digest) == 64


def test_ledger_refuses_tampered_artifact(corpus):
    """THE loader discipline: one flipped byte on disk and the whole
    ledger refuses to load as truth."""
    root, ledger, _, _ = corpus
    victim = athlete_dir(root, 2003) / "hidden_trace.csv"
    text = victim.read_text(encoding="utf-8")
    victim.write_text(text.replace("2003.0,", "2009.0,", 1),
                      encoding="utf-8")
    with pytest.raises(LedgerMismatchError, match="hash mismatch"):
        load_ledger(ledger)


def test_ledger_refuses_missing_artifact(corpus):
    root, ledger, _, _ = corpus
    (athlete_dir(root, 2004) / "sessions.csv").unlink()
    with pytest.raises(LedgerMismatchError, match="does not exist"):
        load_ledger(ledger)


def test_resume_skips_verified_and_is_idempotent(corpus):
    """Run twice: the second build writes nothing new — byte-compare
    the ledger and every artifact."""
    root, ledger, manifest, _ = corpus
    def artifact_bytes() -> bytes:
        return b"".join(p.read_bytes() for p in sorted(
            p for p in root.rglob("*") if p.is_file()
            and p.name not in ("ledger.jsonl", "manifest.json")))
    before = artifact_bytes()
    stats = build_corpus(range(2001, 2006), root, synthetic_producer,
                         ledger_path=ledger, manifest_path=manifest,
                         log=lambda *_: None)
    after = artifact_bytes()
    assert stats == {"built": 0, "skipped": 5}
    assert before == after


def test_corrupted_partial_refuses_resume(corpus):
    """A row whose artifact no longer verifies is a corrupted partial:
    refused, never silently re-built over."""
    root, ledger, manifest, _ = corpus
    victim = athlete_dir(root, 2002) / "hidden_trace.csv"
    victim.write_text("corrupted\n", encoding="utf-8")
    with pytest.raises(LedgerMismatchError, match="corrupted partial"):
        build_corpus(range(2001, 2006), root, synthetic_producer,
                     ledger_path=ledger, manifest_path=manifest,
                     log=lambda *_: None)


def test_holdout_guard_refuses_without_override(tmp_path):
    """The BENCHMARK seed rule made mechanical: 3001+ needs the
    override, and the refusal NAMES the guard. The range starts
    EXACTLY at the boundary — a guard that only bites on 3002 would
    let the first holdout athlete through."""
    root = tmp_path / "corpus"
    with pytest.raises(HoldoutGuardError, match="HOLDOUT"):
        build_corpus(range(3001, 3002), root, synthetic_producer,
                     ledger_path=root / "ledger.jsonl",
                     manifest_path=root / "manifest.json",
                     log=lambda *_: None)


def test_holdout_guard_boundary_is_exact(tmp_path):
    """3000 is corpus territory; 3001 is holdout. The boundary seed
    itself is what off-by-ones bite on."""
    root = tmp_path / "corpus"
    build_corpus(range(2999, 3001), root, synthetic_producer,
                 ledger_path=root / "ledger.jsonl",
                 manifest_path=root / "manifest.json",
                 log=lambda *_: None)
    assert [r.seed for r in load_ledger(root / "ledger.jsonl")] == [2999, 3000]


def test_holdout_override_honored_and_loud(tmp_path):
    root = tmp_path / "corpus"
    notes: list[str] = []
    build_corpus(range(3001, 3002), root, synthetic_producer,
                 ledger_path=root / "ledger.jsonl",
                 manifest_path=root / "manifest.json",
                 holdout_override=True, log=notes.append)
    assert any("OVERRIDE" in n for n in notes)
    assert [r.seed for r in load_ledger(root / "ledger.jsonl")] == [3001]


def test_manifest_reconciles_with_ledger(corpus):
    root, ledger, manifest, _ = corpus
    totals = totals_reconcile(manifest, ledger)
    assert totals["athletes"] == 5
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    assert manifest_data[0]["athletes"] == 5
    assert manifest_data[0]["command"].startswith("build_corpus seeds")


def test_manifest_reconcile_refuses_lying_totals(corpus):
    root, ledger, manifest, _ = corpus
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data[0]["athletes"] = 500
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(LedgerMismatchError, match="claims 500"):
        totals_reconcile(manifest, ledger)


def test_replay_proof_synthetic_slice(corpus):
    """The sampled replay proof, wrapped so it can't rot: rebuild the
    slice from the ledger's seeds and byte-compare every artifact."""
    root, ledger, _, _ = corpus
    rows = load_ledger(ledger, verify=False)
    replay_root = root.parent / "replay"
    build_corpus(range(rows[0].seed, rows[-1].seed + 1), replay_root,
                 synthetic_producer,
                 ledger_path=replay_root / "ledger.jsonl",
                 manifest_path=replay_root / "manifest.json",
                 log=lambda *_: None)
    for r in rows:
        for name, digest in r.artifacts.items():
            assert (root / name).read_bytes() == (replay_root / name).read_bytes()
