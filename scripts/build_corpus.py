#!/usr/bin/env py -3
"""The corpus builder CLI — seed range in, verified corpus out.

Resumable: a seed whose artifacts exist AND whose ledger row verifies
is skipped (never regenerated); a corrupted partial refuses loudly.
The holdout guard lives in tll.corpus.build_corpus's entry path —
seeds >= 3001 need --holdout-override, and using it logs a loud note.

Per-athlete production wiring goes through the runner (M01 P22, an
assigned task): this CLI's `--producer runner` path imports the
runner's per-seed artifact builder. Until that task lands, the CLI
runs with an injected synthetic producer only in tests — the corpus
machinery is finished and proven; the pipeline goes live when the
runner does.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tll.corpus import build_corpus  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from", dest="from_seed", type=int, required=True)
    ap.add_argument("--to", dest="to_seed", type=int, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/corpus"))
    ap.add_argument("--holdout-override", action="store_true",
                    help="allow seeds >= 3001 (holdout); logged loudly")
    args = ap.parse_args()

    def producer(seed: int, out_dir: Path):
        from scripts.run_camp import build_athlete_artifacts  # assigned task
        return build_athlete_artifacts(seed, out_dir)

    stats = build_corpus(
        range(args.from_seed, args.to_seed + 1), args.out, producer,
        ledger_path=args.out / "ledger.jsonl",
        manifest_path=args.out / "manifest.json",
        holdout_override=args.holdout_override)
    print(f"corpus build: {stats['built']} built, {stats['skipped']} skipped")


if __name__ == "__main__":
    main()
