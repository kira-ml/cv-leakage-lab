"""Analyse the purge/embargo grid against the independent truth."""

from __future__ import annotations

import argparse
import csv
import json
import sys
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
from cvlab.metrics import bootstrap_ci, rank_desc  # noqa: E402
from cvlab.runner import load_json  # noqa: E402


def load_seeds(path: Path) -> list[dict]:
    files = sorted(path.glob("seed_*.json"))
    if not files:
        raise FileNotFoundError(path)
    return [load_json(f) for f in files]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="h20_high")
    ap.add_argument(
        "--results", default=str(ROOT / "results" / "synthetic" / "sensitivity")
    )
    ap.add_argument("--truth", default=str(ROOT / "results" / "synthetic" / "truth"))
    ap.add_argument("--out", default=str(ROOT / "results" / "summary"))
    args = ap.parse_args()

    regime = args.regime
    rows = load_seeds(Path(args.results) / regime)
    truth_results = load_seeds(Path(args.truth) / regime)
    truth = compute_truth(truth_results)
    truth_boot = truth_bootstrap(truth_results, n_boot=2_000, seed=12345)
    models = truth["models"]
    truth_ic = np.array([truth["ic"][m] for m in models])
    truth_rank = np.array([truth["rank"][m] for m in models])
    width = bottom_quartile_width(len(models))

    cells = sorted(
        rows[0]["cells"].keys(),
        key=lambda k: (rows[0]["cells"][k]["purge"], rows[0]["cells"][k]["embargo"]),
    )
    out_cells = []
    for key in cells:
        bqr, tau, bias, regret, train_frac, selected_idx = [], [], [], [], [], []
        bias_leaky, bias_fast, gap = [], [], []
        for row in rows:
            cell = row["cells"][key]
            scores = np.array([cell["scores"][m] for m in models])
            idx = int(np.argmax(scores))
            selected_idx.append(idx)
            bqr.append(float(is_bottom_quartile(int(truth_rank[idx]), len(models))))
            tau.append(float(kendalltau(scores, truth_ic).statistic))
            bias.append(float(scores[idx] - truth_ic[idx]))
            regret.append(float(truth_ic[idx] - truth_ic.max()))
            train_frac.append(float(cell["fold_summary"]["mean_train_frac"]))
            i_leaky = models.index("gbm_deep_slow")
            i_fast = models.index("ridge_fast_a1")
            bias_leaky.append(float(scores[i_leaky] - truth_ic[i_leaky]))
            bias_fast.append(float(scores[i_fast] - truth_ic[i_fast]))
            gap.append(float(scores[i_leaky] - scores[i_fast]))
        bqr = np.asarray(bqr)
        bqr_mean, bqr_lo, bqr_hi = bootstrap_ci(bqr, seed=11)
        tau_mean, tau_lo, tau_hi = bootstrap_ci(np.asarray(tau), seed=12)
        bias_mean, bias_lo, bias_hi = bootstrap_ci(np.asarray(bias), seed=13)
        reg_mean, reg_lo, reg_hi = bootstrap_ci(np.asarray(regret), seed=14)
        bl_mean, bl_lo, bl_hi = bootstrap_ci(np.asarray(bias_leaky), seed=15)
        bf_mean, bf_lo, bf_hi = bootstrap_ci(np.asarray(bias_fast), seed=16)
        gap_mean, gap_lo, gap_hi = bootstrap_ci(np.asarray(gap), seed=17)
        out_cells.append(
            {
                "key": key,
                "purge": int(rows[0]["cells"][key]["purge"]),
                "embargo": int(rows[0]["cells"][key]["embargo"]),
                "n": len(rows),
                "bottom_quartile_rate": {
                    "mean": bqr_mean,
                    "ci_lo": bqr_lo,
                    "ci_hi": bqr_hi,
                },
                "bottom_quartile_rate_truth": bottom_quartile_under_truth(
                    np.asarray(selected_idx), truth_boot
                ),
                "kendall_tau": {
                    "mean": tau_mean,
                    "ci_lo": tau_lo,
                    "ci_hi": tau_hi,
                },
                "selected_bias": {
                    "mean": bias_mean,
                    "ci_lo": bias_lo,
                    "ci_hi": bias_hi,
                },
                "leaky_bias": {
                    "mean": bl_mean,
                    "ci_lo": bl_lo,
                    "ci_hi": bl_hi,
                },
                "fast_bias": {
                    "mean": bf_mean,
                    "ci_lo": bf_lo,
                    "ci_hi": bf_hi,
                },
                "leaky_minus_fast": {
                    "mean": gap_mean,
                    "ci_lo": gap_lo,
                    "ci_hi": gap_hi,
                },
                "regret": {
                    "mean": reg_mean,
                    "ci_lo": reg_lo,
                    "ci_hi": reg_hi,
                    "worst": float(np.min(regret)),
                },
                "mean_train_frac": float(np.mean(train_frac)),
                "selection_frequency": {
                    m: int(sum(1 for r in rows if r["cells"][key]["selected"] == m))
                    for m in models
                },
            }
        )

    h = rows[0]["horizon"]
    by_key = {c["key"]: c for c in out_cells}

    def _paired_value(row, key, field):
        cell = row["cells"][key]
        scores = np.array([cell["scores"][m] for m in models])
        if field == "leaky":
            i = models.index("gbm_deep_slow")
            return float(scores[i] - truth_ic[i])
        i = int(np.argmax(scores))
        return float(scores[i] - truth_ic[i])

    def _paired_contrast(key_a, key_b, field, seed):
        diff = np.array(
            [
                _paired_value(row, key_a, field) - _paired_value(row, key_b, field)
                for row in rows
            ]
        )
        mean, lo, hi = bootstrap_ci(diff, n_boot=10_000, seed=seed)
        return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n": int(diff.size)}

    pairs = (
        ("p0_e0", "p20_e20"),
        ("p0_e0", "p40_e40"),
        ("p0_e0", "p0_e20"),
        ("p0_e0", "p20_e0"),
    )
    paired_contrasts = {
        f"{a}_vs_{b}": {
            "leaky_bias": _paired_contrast(a, b, "leaky", 31),
            "selected_bias": _paired_contrast(a, b, "selected", 32),
        }
        for a, b in pairs
        if a in by_key and b in by_key
    }

    hh = by_key.get(f"p{h}_e{h}")
    zero = by_key.get("p0_e0")
    min_bqr = min(c["bottom_quartile_rate"]["mean"] for c in out_cells)
    rule = None
    if hh is not None and zero is not None:
        zero_bqr = zero["bottom_quartile_rate"]["mean"]
        reduction_applicable = zero_bqr > 0.0
        reduction_ok = bool(
            reduction_applicable
            and hh["bottom_quartile_rate"]["mean"] <= 0.5 * zero_bqr
        )
        within = bool(hh["bottom_quartile_rate"]["mean"] - min_bqr <= 0.05)
        rule = {
            "cell_hh": hh["bottom_quartile_rate"]["mean"],
            "cell_00": zero_bqr,
            "grid_min": min_bqr,
            "within_5pp": within,
            "reduction_test_applicable": bool(reduction_applicable),
            "at_least_50pct_below_00": reduction_ok,
            "supported": bool(within and reduction_ok),
        }

    summary = {
        "regime": regime,
        "horizon": int(h),
        "n_seeds": len(rows),
        "truth": {
            "models": models,
            "ic": truth["ic"],
            "se": truth["se"],
            "rank": truth["rank"],
            "bottom_quartile_width": width,
        },
        "cells": out_cells,
        "paired_contrasts": paired_contrasts,
        "decision_rule": rule,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"sensitivity_{regime}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (out_dir / f"sensitivity_{regime}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "purge",
                "embargo",
                "bqr",
                "bqr_lo",
                "bqr_hi",
                "bqr_truth_p50",
                "tau",
                "selected_bias",
                "leaky_bias",
                "leaky_minus_fast",
                "regret",
                "worst_regret",
                "train_frac",
            ]
        )
        for c in out_cells:
            w.writerow(
                [
                    c["purge"],
                    c["embargo"],
                    c["bottom_quartile_rate"]["mean"],
                    c["bottom_quartile_rate"]["ci_lo"],
                    c["bottom_quartile_rate"]["ci_hi"],
                    c["bottom_quartile_rate_truth"]["p50"],
                    c["kendall_tau"]["mean"],
                    c["selected_bias"]["mean"],
                    c["leaky_bias"]["mean"],
                    c["leaky_minus_fast"]["mean"],
                    c["regret"]["mean"],
                    c["regret"]["worst"],
                    c["mean_train_frac"],
                ]
            )
    print(json.dumps({"regime": regime, "decision_rule": rule}, indent=2))
    print(f"wrote {out_dir / f'sensitivity_{regime}.json'}")


if __name__ == "__main__":
    main()
