"""Aggregate the synthetic benchmark and write the summary used by the report.

The truth directory is required for the confirmatory summary.  Falling back to
the selection paths would let the selected model's own holdout contribute to
the ranking it is judged against.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.analysis import pool_regimes, summarize_regime  # noqa: E402
from cvlab.runner import HEADLINE_PROTOCOLS, load_json  # noqa: E402


def load_seeds(path: Path) -> list[dict]:
    files = sorted(path.glob("seed_*.json"))
    if not files:
        raise FileNotFoundError(f"no seed files in {path}")
    return [load_json(f) for f in files]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "synthetic" / "main"))
    ap.add_argument("--truth", default=str(ROOT / "results" / "synthetic" / "truth"))
    ap.add_argument("--out", default=str(ROOT / "results" / "summary"))
    ap.add_argument("--protocols", default=",".join(HEADLINE_PROTOCOLS))
    ap.add_argument("--allow-same-path-truth", action="store_true")
    args = ap.parse_args()

    protocols = tuple(args.protocols.split(","))
    root = Path(args.results)
    truth_root = Path(args.truth)
    regimes = sorted([p for p in root.iterdir() if p.is_dir()])
    summaries = {}
    for regime_dir in regimes:
        results = load_seeds(regime_dir)
        truth_dir = truth_root / regime_dir.name
        truth_results = None
        if truth_dir.exists() and list(truth_dir.glob("seed_*.json")):
            truth_results = load_seeds(truth_dir)
            try:
                source = str(truth_dir.resolve().relative_to(ROOT))
            except ValueError:
                source = str(truth_dir)
        elif args.allow_same_path_truth:
            truth_results = results
            source = "same_path_fallback"
            print(f"WARNING: {regime_dir.name} uses same-path truth")
        else:
            raise FileNotFoundError(
                f"missing independent truth for {regime_dir.name} in {truth_dir}"
            )
        summaries[regime_dir.name] = summarize_regime(
            results, protocols, regime_dir.name, truth_results=truth_results
        )
        summaries[regime_dir.name]["truth_source"] = source
        print(
            f"{regime_dir.name}: {len(results)} selection seeds, "
            f"{len(truth_results)} truth seeds"
        )

    out = {
        "protocols": list(protocols),
        "regimes": summaries,
        "pooled": pool_regimes(summaries, protocols),
    }
    out_path = Path(args.out) / "main_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
