"""Tie-robust rank agreement.

The truth's ranks 2-4 are near-duplicate all-feature ridges (spread 0.0001
against SE 0.0014).  Kendall tau on the continuous truth values treats those
tiny differences as real.  This script reports (a) tau on a six-model subset
with the duplicates removed, and (b) tau on the full zoo with truth ICs rounded
to three decimals, so the near-ties are actual ties.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
DROP = {"ridge_all_a1e4", "ridge_all_a1e6"}
PROTOCOLS = ("naive_kfold", "walk_forward", "purged_kfold", "cpcv")


def main() -> None:
    main = json.loads(
        (ROOT / "results" / "summary" / "main_summary.json").read_text(encoding="utf-8")
    )
    out = {}
    for regime, s in main["regimes"].items():
        models = s["truth"]["models"]
        keep = [m for m in models if m not in DROP]
        ic = np.array([s["truth"]["ic"][m] for m in models])
        keep_idx = [models.index(m) for m in keep]
        rounded = np.round(ic, 3)
        rows = {}
        for p in PROTOCOLS:
            tau6, tau_round = [], []
            for row in s["seed_metrics"]:
                if row["protocol"] != p:
                    continue
                scores = np.array(row["scores"])
                tau6.append(kendalltau(scores[keep_idx], ic[keep_idx]).statistic)
                tau_round.append(kendalltau(scores, rounded).statistic)
            rows[p] = {
                "tau_six_models_mean": float(np.mean(tau6)),
                "tau_rounded_truth_mean": float(np.mean(tau_round)),
                "n": len(tau6),
            }
        out[regime] = rows
        print(regime)
        for p, v in rows.items():
            print(
                f"  {p:16s} six={v['tau_six_models_mean']:+.3f} "
                f"rounded={v['tau_rounded_truth_mean']:+.3f}"
            )

    path = ROOT / "results" / "summary" / "tie_robust_tau.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = [
        "| regime | protocol | tau (6 models) | tau (truth rounded 3dp) |",
        "|---|---|---|---|",
    ]
    for regime, rows in out.items():
        for p, v in rows.items():
            lines.append(
                f"| {regime} | {p} | {v['tau_six_models_mean']:+.3f} | "
                f"{v['tau_rounded_truth_mean']:+.3f} |"
            )
    (ROOT / "results" / "summary" / "tables" / "tie_robust_tau.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
