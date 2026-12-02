"""Summarise the zero-signal null calibration."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.runner import HEADLINE_PROTOCOLS, load_json  # noqa: E402


def load_seeds(path: Path) -> list[dict]:
    files = sorted(path.glob("seed_*.json"))
    if not files:
        raise FileNotFoundError(path)
    return [load_json(f) for f in files]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "synthetic" / "null"))
    ap.add_argument("--out", default=str(ROOT / "results" / "summary"))
    args = ap.parse_args()

    root = Path(args.results)
    summary = {}
    for regime_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        rows = load_seeds(regime_dir)
        models = rows[0]["protocols"][HEADLINE_PROTOCOLS[0]]["model_order"]
        protocols = [p for p in HEADLINE_PROTOCOLS if p in rows[0]["protocols"]]
        out = {"n_seeds": len(rows), "models": models, "protocols": {}}
        for p in protocols:
            model_rows = {}
            all_values = []
            for m in models:
                vals = np.array(
                    [r["protocols"][p]["scores"][m] for r in rows], dtype=float
                )
                all_values.extend(vals.tolist())
                model_rows[m] = {
                    "mean": float(np.mean(vals)),
                    "median": float(np.median(vals)),
                    "p95": float(np.quantile(vals, 0.95)),
                    "max": float(np.max(vals)),
                    "min": float(np.min(vals)),
                }
            all_values = np.asarray(all_values)
            out["protocols"][p] = {
                "by_model": model_rows,
                "pooled_p95": float(np.quantile(all_values, 0.95)),
                "pooled_max": float(np.max(all_values)),
            }
        summary[regime_dir.name] = out
        print(f"{regime_dir.name}: {len(rows)} seeds")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "null_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (out_dir / "null_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["regime", "protocol", "model", "mean", "median", "p95", "max"])
        for regime, data in summary.items():
            for p, pdata in data["protocols"].items():
                for m, mdata in pdata["by_model"].items():
                    w.writerow(
                        [
                            regime,
                            p,
                            m,
                            mdata["mean"],
                            mdata["median"],
                            mdata["p95"],
                            mdata["max"],
                        ]
                    )
    print(f"wrote {out_dir / 'null_summary.json'}")


if __name__ == "__main__":
    main()
