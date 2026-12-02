"""Robustness of the headline to model-zoo duplication and quartile width.

Reads the raw seed files, so it does not depend on the aggregate summary's
choices.  Two checks:

1. Drop the two near-duplicate all-feature ridge models and recompute BQR with
   six candidates, under both the strict bottom-quartile width and a fixed 25%
   width.
2. Report the worst-model rate, which does not depend on the quartile width.
3. Leave-one-model-out: drop the leak-prone candidate and report both widths,
   so a changing denominator cannot hide a near-bottom selection.
"""

from __future__ import annotations

import json
import sys
from math import ceil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.analysis import compute_truth, is_bottom_quartile  # noqa: E402

DROP = {"ridge_all_a1e4", "ridge_all_a1e6"}
PROTOCOLS = ("naive_kfold", "walk_forward", "purged_kfold", "cpcv")


def fixed_25_width(n_models: int) -> int:
    """Bottom-quartile width at a fixed 25% threshold (at least two)."""
    return max(2, ceil(0.25 * n_models))


def load_seeds(path: Path) -> list[dict]:
    return [
        json.loads(f.read_text(encoding="utf-8"))
        for f in sorted(path.glob("seed_*.json"))
    ]


def main() -> None:
    summary = {}
    loo_summary = {}
    for regime_dir in sorted(
        p for p in (ROOT / "results" / "synthetic" / "main").iterdir() if p.is_dir()
    ):
        regime = regime_dir.name
        main_rows = load_seeds(regime_dir)
        truth_rows = load_seeds(ROOT / "results" / "synthetic" / "truth" / regime)
        truth = compute_truth(truth_rows)
        from cvlab.metrics import rank_desc

        models = [m for m in truth["models"] if m not in DROP]
        truth_ic = np.array([truth["ic"][m] for m in models])
        truth_rank = rank_desc(truth_ic)
        out = {"n_models": len(models), "protocols": {}}
        fixed_width = fixed_25_width(len(models))
        for p in PROTOCOLS:
            bqr, fixed_bqr, worst = [], [], []
            for row in main_rows:
                scores = np.array([row["protocols"][p]["scores"][m] for m in models])
                idx = int(np.argmax(scores))
                bqr.append(float(is_bottom_quartile(int(truth_rank[idx]), len(models))))
                fixed_bqr.append(float(truth_rank[idx] > len(models) - fixed_width))
                worst.append(float(truth_rank[idx] == len(models)))
            out["protocols"][p] = {
                "bottom_quartile_rate": float(np.mean(bqr)),
                "bottom_quartile_rate_fixed25": float(np.mean(fixed_bqr)),
                "fixed25_width": fixed_width,
                "worst_model_rate": float(np.mean(worst)),
                "n": len(bqr),
            }
        summary[regime] = out

        # Leave-one-model-out: remove the deliberately leak-prone candidate.
        loo_models = [m for m in truth["models"] if m != "gbm_deep_slow"]
        loo_ic = np.array([truth["ic"][m] for m in loo_models])
        loo_rank = rank_desc(loo_ic)
        loo_out = {"n_models": len(loo_models), "protocols": {}}
        loo_fixed_width = fixed_25_width(len(loo_models))
        for p in PROTOCOLS:
            bqr, fixed_bqr, worst, selected = [], [], [], []
            for row in main_rows:
                scores = np.array(
                    [row["protocols"][p]["scores"][m] for m in loo_models]
                )
                idx = int(np.argmax(scores))
                bqr.append(
                    float(is_bottom_quartile(int(loo_rank[idx]), len(loo_models)))
                )
                fixed_bqr.append(
                    float(loo_rank[idx] > len(loo_models) - loo_fixed_width)
                )
                worst.append(float(loo_rank[idx] == len(loo_models)))
                selected.append(loo_models[idx])
            from collections import Counter

            loo_out["protocols"][p] = {
                "bottom_quartile_rate": float(np.mean(bqr)),
                "bottom_quartile_rate_fixed25": float(np.mean(fixed_bqr)),
                "fixed25_width": loo_fixed_width,
                "worst_model_rate": float(np.mean(worst)),
                "selection_frequency": dict(Counter(selected)),
                "n": len(bqr),
            }
        loo_summary[regime] = loo_out
        print(
            regime,
            {
                p: (
                    round(v["bottom_quartile_rate"], 3),
                    round(v["bottom_quartile_rate_fixed25"], 3),
                )
                for p, v in out["protocols"].items()
            },
            "LOO (strict, fixed25)",
            {
                p: (
                    round(v["bottom_quartile_rate"], 3),
                    round(v["bottom_quartile_rate_fixed25"], 3),
                )
                for p, v in loo_out["protocols"].items()
            },
        )

    out_path = ROOT / "results" / "summary" / "robustness_six_models.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "| regime | protocol | BQR strict | BQR fixed 25% | worst-model rate |",
        "|---|---|---|---|---|",
    ]
    for regime, data in summary.items():
        for p, v in data["protocols"].items():
            lines.append(
                f"| {regime} | {p} | {v['bottom_quartile_rate']:.2f} | "
                f"{v['bottom_quartile_rate_fixed25']:.2f} | {v['worst_model_rate']:.2f} |"
            )
    (ROOT / "results" / "summary" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "summary" / "tables" / "robustness_six_models.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    loo_path = ROOT / "results" / "summary" / "robustness_leave_one_out.json"
    loo_path.write_text(json.dumps(loo_summary, indent=2), encoding="utf-8")
    loo_lines = [
        "| regime | protocol | BQR strict | BQR fixed 25% | worst-model rate | selected |",
        "|---|---|---|---|---|---|",
    ]
    for regime, data in loo_summary.items():
        for p, v in data["protocols"].items():
            selected = ", ".join(
                f"{k}:{n}" for k, n in v["selection_frequency"].items()
            )
            loo_lines.append(
                f"| {regime} | {p} | {v['bottom_quartile_rate']:.2f} | "
                f"{v['bottom_quartile_rate_fixed25']:.2f} | "
                f"{v['worst_model_rate']:.2f} | {selected} |"
            )
    (
        ROOT / "results" / "summary" / "tables" / "robustness_leave_one_out.md"
    ).write_text("\n".join(loo_lines) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    print(f"wrote {loo_path}")


if __name__ == "__main__":
    main()
