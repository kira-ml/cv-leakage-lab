"""Extract the exact headline numbers quoted in the note and one-pager."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary"


def load(name):
    p = SUMMARY / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def rate(d):
    return {
        "mean": d["mean"],
        "ci": [d["ci_lo"], d["ci_hi"]],
        "pct": f"{100 * d['mean']:.1f}%",
        "pct_ci": f"{100 * d['ci_lo']:.1f}%–{100 * d['ci_hi']:.1f}%",
    }


def main() -> None:
    main = load("main_summary.json")
    claims = {}
    if main:
        for regime in ("h20_high", "h20_low", "h5_high", "h5_low"):
            s = main["regimes"][regime]
            claims[regime] = {
                p: {
                    "bqr": rate(s["protocols"][p]["bottom_quartile_rate"]),
                    "worst_model_rate": rate(s["protocols"][p]["worst_model_rate"]),
                    "tau": {
                        "mean": s["protocols"][p]["kendall_tau"]["mean"],
                        "ci": [
                            s["protocols"][p]["kendall_tau"]["ci_lo"],
                            s["protocols"][p]["kendall_tau"]["ci_hi"],
                        ],
                    },
                    "selected_bias": {
                        "mean": s["protocols"][p]["selected_bias"]["mean"],
                        "ci": [
                            s["protocols"][p]["selected_bias"]["ci_lo"],
                            s["protocols"][p]["selected_bias"]["ci_hi"],
                        ],
                    },
                }
                for p in ("naive_kfold", "walk_forward", "purged_kfold", "cpcv")
            }
            claims[regime]["truth_bottom_two"] = [
                m
                for m, r in sorted(s["truth"]["rank"].items(), key=lambda kv: kv[1])
                if r > len(s["truth"]["models"]) - s["truth"]["bottom_quartile_width"]
            ]
            claims[regime]["contrasts"] = s.get("contrasts")

    sens = load("sensitivity_h20_high.json")
    if sens:
        claims["sensitivity_h20_high"] = {
            "decision_rule": sens.get("decision_rule"),
            "cells": {
                c["key"]: {
                    "purge": c["purge"],
                    "embargo": c["embargo"],
                    "bqr": rate(c["bottom_quartile_rate"]),
                }
                for c in sens["cells"]
            },
        }

    null = load("null_summary.json")
    if null:
        claims["null"] = {}
        for regime, data in null.items():
            claims["null"][regime] = {
                p: {
                    "gbm_deep_slow": data["protocols"][p]["by_model"]["gbm_deep_slow"],
                    "ridge_fast": data["protocols"][p]["by_model"]["ridge_fast_a1"],
                }
                for p in data["protocols"]
            }

    inj = load("injection_summary.json")
    if inj:
        claims["injections"] = {
            v: {
                "bqr": d.get("bottom_quartile_rate"),
                "selected_bias_same_path": d.get("selected_bias_same_path"),
            }
            for v, d in inj["variants"].items()
        }
        claims["injections"]["null_screen"] = inj.get("null_screen")

    real = load("real_summary.json")
    if real:
        claims["real"] = {}
        for hname, data in real.items():
            claims["real"][hname] = {
                "holdout_top_model": data["holdout_top_model"],
                "holdout_top_prob": data["holdout_top_model_prob"],
                "protocols": {
                    p: {
                        "selected": v["selected"],
                        "holdout_ic": v["selected_holdout_ic"],
                        "holdout_rank": v["selected_holdout_rank"],
                        "prob_bottom_quartile": v["selected_prob_bottom_quartile"],
                        "tau": v["kendall_tau"],
                        "gap": v["cv_holdout_gap"],
                    }
                    for p, v in data["protocols"].items()
                },
            }

    SUMMARY.mkdir(parents=True, exist_ok=True)
    (SUMMARY / "claims.json").write_text(json.dumps(claims, indent=2), encoding="utf-8")
    print(json.dumps(claims, indent=2)[:4000])


if __name__ == "__main__":
    main()
