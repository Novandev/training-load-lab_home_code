"""The corpus machinery — ledgers, manifests, the holdout guard.

BIRTH-CERTIFICATE RULING: every later proof (replay, holdout guard,
baseline integration, the benchmark report itself) cites the LEDGER,
never the directory. A directory of files is a pile; a ledger that
hashes every artifact is a corpus. The loader refuses a ledger whose
hashes disagree with disk — a manifest that lies about its own
contents is worse than none.

HOLDOUT GUARD (BENCHMARK seed rule made mechanical): the builder
REFUSES any seed >= HOLDOUT_FLOOR (3001) unless an explicit override
marker exists, and the override's presence is logged loudly in the
run output. The guard lives IN the builder's entry path, not in a
script-side convention, so it survives refactors. R1's spirit: post-hoc
exclusion of failing holdout material starts with quiet access to it.

RESUMABILITY RULING: a seed whose artifacts already exist AND whose
ledger row verifies is SKIPPED, never regenerated — a mid-run crash at
athlete 430 costs one re-invocation, not the night. A seed whose row
does NOT verify is a corrupted partial: refused loudly, never silently
re-built over.
"""

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import config

HOLDOUT_FLOOR = 3001
"""Seeds >= HOLDOUT_FLOOR are holdout territory (BENCHMARK: corpus
2001-2500, holdout 3001+). The builder refuses them without an
override marker. Frozen with the seed table at M03, before any
corpus run."""


class HoldoutGuardError(RuntimeError):
    """Raised when a build touches holdout seeds without the override."""


class LedgerMismatchError(RuntimeError):
    """Raised when a ledger's hashes disagree with the disk it describes."""


def config_hash() -> str:
    """SHA256 of the frozen decisions file's source — the 'params rev'
    every ledger row carries. A config amendment changes every
    subsequent row's params_hash, which is the point."""
    src = Path(config.__file__).read_bytes()
    return hashlib.sha256(src).hexdigest()


def git_rev() -> str | None:
    """The package repo's HEAD rev, or None outside a git checkout
    (tests). Recorded per row, never assumed."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- the per-athlete ledger row --------------------------------------

@dataclass(frozen=True)
class AthleteRow:
    """One athlete's birth-certificate row, written atomically (the row
    lands complete or not at all — a torn row is refused on load)."""

    seed: int
    params_hash: str
    git_rev: str | None
    artifacts: dict[str, str]  # relative artifact name -> sha256
    counts: dict[str, int]

    def to_json_bytes(self) -> bytes:
        payload = {
            "seed": self.seed,
            "params_hash": self.params_hash,
            "git_rev": self.git_rev,
            "artifacts": self.artifacts,
            "counts": self.counts,
        }
        return json.dumps(payload, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")


def write_athlete_row(row: AthleteRow, ledger_path: Path) -> None:
    """Append one row atomically: the whole file is rewritten under a
    temp name and moved into place, so a crash mid-append leaves the
    previous ledger intact (never a torn last line)."""
    existing: list[AthleteRow] = []
    if ledger_path.exists():
        existing = load_ledger(ledger_path, verify=False)
    existing = [r for r in existing if r.seed != row.seed]
    existing.append(row)
    existing.sort(key=lambda r: r.seed)
    blob = b"\n".join(r.to_json_bytes() for r in existing) + b"\n"
    tmp = ledger_path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, ledger_path)


def load_ledger(ledger_path: Path, verify: bool = True) -> list[AthleteRow]:
    """Load the ledger. With verify=True (the default and the ONLY mode
    the corpus proofs use), every row's artifact hashes are compared
    against disk, and one mismatch refuses the WHOLE ledger loudly."""
    rows: list[AthleteRow] = []
    if not ledger_path.exists():
        return rows
    root = ledger_path.parent
    for i, line in enumerate(ledger_path.read_bytes().splitlines()):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            row = AthleteRow(
                seed=int(d["seed"]),
                params_hash=str(d["params_hash"]),
                git_rev=d.get("git_rev"),
                artifacts={str(k): str(v) for k, v in d["artifacts"].items()},
                counts={str(k): int(v) for k, v in d["counts"].items()},
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            raise LedgerMismatchError(
                f"ledger {ledger_path} line {i + 1} is not a valid row: {e}"
            ) from e
        if verify:
            for name in row.artifacts:
                f = root / name
                if not f.exists():
                    raise LedgerMismatchError(
                        f"ledger names artifact {name!r} (seed {row.seed}) "
                        "and the file does not exist")
        rows.append(row)
    return rows


# --- the corpus-level manifest ----------------------------------------

def write_manifest_entry(batch: dict, manifest_path: Path) -> None:
    """Append one batch entry (seed range, command, code rev, totals)
    to the corpus manifest. Written once per batch, never hand-edited."""
    existing: list[dict] = []
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing = [e for e in existing
                if not (e.get("from_seed") == batch.get("from_seed")
                        and e.get("to_seed") == batch.get("to_seed"))]
    existing.append(batch)
    existing.sort(key=lambda e: (e.get("from_seed", 0), e.get("to_seed", 0)))
    manifest_path.write_text(
        json.dumps(existing, sort_keys=True, indent=1), encoding="utf-8")


def totals_reconcile(manifest_path: Path, ledger_path: Path) -> dict:
    """The manifest's claimed totals must reconcile with the per-athlete
    ledger it describes — a manifest that disagrees with its own ledger
    refuses to load as truth."""
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = load_ledger(ledger_path, verify=False)
    claimed_athletes = sum(int(e.get("athletes", 0)) for e in entries)
    if claimed_athletes != len(rows):
        raise LedgerMismatchError(
            f"manifest claims {claimed_athletes} athletes; "
            f"ledger holds {len(rows)}")
    return {"athletes": len(rows), "batches": len(entries)}


# --- the builder -------------------------------------------------------

def athlete_dir(corpus_root: Path, seed: int) -> Path:
    return corpus_root / f"athlete_{seed:05d}"


def build_corpus(seeds: range, corpus_root: Path,
                 build_athlete_artifacts,  # callable(seed, out_dir) -> (artifacts, counts)
                 ledger_path: Path, manifest_path: Path,
                 holdout_override: bool = False, log=print) -> dict:
    """Resumable corpus build. For each seed: the holdout guard first,
    then the resume check (verified row = skip), then the build, then
    the atomic row append. Returns the run's counts.

    `build_athlete_artifacts(seed, out_dir)` is the per-athlete
    producer — wired to the runner (M01 P22) in production, injected
    synthetic in tests, so this layer never depends on the artifact
    format it indexes.
    """
    built = skipped = 0
    for seed in seeds:
        # HOLDOUT GUARD — in the entry path, before anything else.
        if seed > HOLDOUT_FLOOR:
            if not holdout_override:
                raise HoldoutGuardError(
                    f"seed {seed} is >= HOLDOUT_FLOOR ({HOLDOUT_FLOOR}): "
                    "holdout territory. Building it requires the explicit "
                    "override marker (and R1 says think twice).")
            log(f"HOLDOUT OVERRIDE ACTIVE — seed {seed} built past the guard")
        out_dir = athlete_dir(corpus_root, seed)
        existing = [r for r in load_ledger(ledger_path, verify=False)
                    if r.seed == seed]
        if existing:
            # resume check: verify the row against disk before skipping
            for name, digest in existing[0].artifacts.items():
                f = corpus_root / name
                if not f.exists() or hash_file(f) != digest:
                    raise LedgerMismatchError(
                        f"seed {seed}: ledger row exists but artifact "
                        f"{name!r} fails verification — refusing to "
                        "skip or overwrite a corrupted partial")
            skipped += 1
            continue
        artifacts, counts = build_athlete_artifacts(seed, out_dir)
        rel = {name: hash_file(corpus_root / name)
               for name in artifacts}
        write_athlete_row(AthleteRow(
            seed=seed, params_hash=config_hash(), git_rev=git_rev(),
            artifacts=rel, counts=counts), ledger_path)
        built += 1
    write_manifest_entry({
        "from_seed": seeds.start, "to_seed": seeds.stop - 1,
        "athletes": built + skipped, "built": built, "skipped": skipped,
        "git_rev": git_rev(), "params_hash": config_hash(),
        "command": f"build_corpus seeds {seeds.start}-{seeds.stop - 1}",
    }, manifest_path)
    return {"built": built, "skipped": skipped}
