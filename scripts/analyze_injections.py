"""Analyse the injected-leakage variants.

For ``screen_full`` the model identity changes (the feature set is selected on
the full development sample), so its CV score is not comparable to the truth
ranking of the original feature sets.  The valid detectability check is the
same-path CV-holdout gap: the holdout labels were not used by the screen.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.analysis import (  # noqa: E402
    bottom_quartile_under_truth,
    bottom_quartile_width,
    compute_truth,
    is_bottom_quartile,
    truth_bootstrap,
)
from cvlab.metrics import bootstrap_ci  # noqa: E402
from cvlab.runner import load_json  # noqa: E402

VARIANTS = ("baseline", "scaler_full", "screen_full")


def load_seeds(path: Path) -> list[dict]:
    files = sorted(path.glob("seed_*.json"))
    if not files:
        raise FileNotFoundError(path)
    return [load_json(f) for f in files]


def _ci(values, seed):
    mean, lo, hi = bootstrap_ci(np.asarray(values, dtype=float), seed=seed)
    return {"mean": float(mean), "ci_lo": float(lo), "ci_hi": float(hi)}


def summarise_variant(rows, truth, truth_boot, variant):
    bqr, tau, selected_bias, gaps, mean_gaps = [], [], [], [], []
    selected_idx, selected_names = [], []
    model_identity_stable = variant in ("baseline", "scaler_full")
    for row in rows:
        v = row["variants"][variant]
        names = list(v["scores"].keys())
        scores = np.array([v["scores"][n] for n in names])
        idx = int(np.argmax(scores))
        selected_idx.append(idx)
        selected_names.append(names[idx])
        hold = np.array([v["holdout_ic"][n] for n in names])
        gaps.append(float(scores[idx] - hold[idx]))
        mean_gaps.append(float(np.mean(scores - hold)))
        if model_identity_stable:
            base_names = [n.replace("__screen_full", "") for n in names]
            truth_ic = np.array([truth["ic"][b] for b in base_names])
            bqr.append(
                float(is_bottom_quartile(int(truth["rank"][names[idx]]), len(truth_ic)))
            )
            tau.append(float(kendalltau(scores, truth_ic).statistic))
            selected_bias.append(float(scores[idx] - truth_ic[idx]))

    out = {
        "variant": variant,
        "n": len(rows),
        "selected_cv": float(
            np.mean(
                [
                    r["variants"][variant]["scores"][r["variants"][variant]["selected"]]
                    for r in rows
                ]
            )
        ),
        "selected_bias_same_path": _ci(gaps, 24),
        "mean_bias_same_path": float(np.mean(mean_gaps)),
        "selection_frequency": dict(Counter(selected_names)),
        "model_identity_stable": model_identity_stable,
    }
    if model_identity_stable:
        out["bottom_quartile_rate"] = _ci(bqr, 21)
        out["bottom_quartile_rate_truth"] = bottom_quartile_under_truth(
            np.asarray(selected_idx), truth_boot
        )
        out["kendall_tau"] = _ci(tau, 22)
        out["selected_bias"] = _ci(selected_bias, 23)
    else:
        out["bottom_quartile_rate"] = None
        out["kendall_tau"] = None
        out["selected_bias"] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results", default=str(ROOT / "results" / "synthetic" / "injections")
    )
    ap.add_argument("--truth", default=str(ROOT / "results" / "synthetic" / "truth"))
    ap.add_argument("--out", default=str(ROOT / "results" / "summary"))
    args = ap.parse_args()

    rows = load_seeds(Path(args.results) / "h20_high")
    truth_results = load_seeds(Path(args.truth) / "h20_high")
    truth = compute_truth(truth_results)
    truth_boot = truth_bootstrap(truth_results, n_boot=2_000, seed=12345)
    variants = {v: summarise_variant(rows, truth, truth_boot, v) for v in VARIANTS}

    chosen_counts = Counter()
    for row in rows:
        for feats in row["variants"]["screen_full"]["chosen_features"].values():
            for f in feats:
                chosen_counts[str(f)] += 1
    variants["screen_full"]["feature_selection_counts"] = dict(chosen_counts)

    null_summary = None
    null_dir = Path(args.results) / "null"
    if null_dir.exists() and list(null_dir.glob("seed_*.json")):
        null_rows = load_seeds(null_dir)
        null_summary = {}
        for v in VARIANTS:
            cv, hold = [], []
            for row in null_rows:
                val = row["variants"][v]
                cv.extend(val["scores"].values())
                hold.extend(val["holdout_ic"].values())
            null_summary[v] = {
                "cv_mean": float(np.mean(cv)),
                "cv_p95": float(np.quantile(cv, 0.95)),
                "cv_max": float(np.max(cv)),
                "holdout_mean": float(np.mean(hold)),
                "holdout_p95": float(np.quantile(hold, 0.95)),
                "n_seeds": len(null_rows),
            }

    out = {
        "truth": {
            "models": truth["models"],
            "ic": truth["ic"],
            "se": truth["se"],
            "rank": truth["rank"],
            "bottom_quartile_width": bottom_quartile_width(len(truth["models"])),
        },
        "variants": variants,
        "null_screen": null_summary,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "injection_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                v: {
                    "selected_bias_same_path": variants[v]["selected_bias_same_path"][
                        "mean"
                    ],
                    "bqr": (
                        variants[v]["bottom_quartile_rate"]["mean"]
                        if variants[v]["bottom_quartile_rate"]
                        else None
                    ),
                }
                for v in VARIANTS
            },
            indent=2,
        )
    )
    if null_summary:
        print("null screen:", json.dumps(null_summary, indent=2))


if __name__ == "__main__":
    main()
