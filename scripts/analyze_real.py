"""Analyse the real-data benchmark with a block-bootstrapped holdout arbiter."""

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

from cvlab.analysis import bottom_quartile_width  # noqa: E402
from cvlab.metrics import block_bootstrap_means, rank_desc  # noqa: E402
from cvlab.runner import load_json  # noqa: E402


def _rank_matrix(boot: np.ndarray) -> np.ndarray:
    return np.vstack([rank_desc(row) for row in boot])


def analyse_horizon(path: Path, block_len: int = 20, n_boot: int = 2000) -> dict:
    main = load_json(path)
    models = list(main["model_order"])
    m = len(models)
    width = bottom_quartile_width(m)
    holdout = np.array([main["holdout_ic"][x] for x in models])
    daily = np.column_stack([main["holdout_daily_ic"][x] for x in models])
    boot = block_bootstrap_means(daily, block_len=block_len, n_boot=n_boot, seed=7)
    boot_rank = _rank_matrix(boot)
    point_rank = rank_desc(holdout)

    model_table = {}
    for j, name in enumerate(models):
        ranks = boot_rank[:, j]
        ic_lo, ic_hi = np.quantile(boot[:, j], [0.025, 0.975])
        model_table[name] = {
            "holdout_ic": float(holdout[j]),
            "holdout_ic_ci": [float(ic_lo), float(ic_hi)],
            "point_rank": int(point_rank[j]),
            "rank_p05": int(np.quantile(ranks, 0.05)),
            "rank_p50": int(np.quantile(ranks, 0.50)),
            "rank_p95": int(np.quantile(ranks, 0.95)),
            "prob_top": float(np.mean(ranks == 1)),
            "prob_bottom_quartile": float(np.mean(ranks > m - width)),
        }

    protocols = {}
    for p, pdata in main["protocols"].items():
        cv = np.array([pdata["scores"][x] for x in models])
        selected = pdata["selected"]
        sel_idx = models.index(selected)
        tau_point = float(kendalltau(cv, holdout).statistic)
        tau_boot = np.array([kendalltau(cv, row).statistic for row in boot])
        sel_ranks = boot_rank[:, sel_idx]
        protocols[p] = {
            "selected": selected,
            "selected_cv": float(cv[sel_idx]),
            "selected_holdout_ic": float(holdout[sel_idx]),
            "selected_holdout_rank": int(point_rank[sel_idx]),
            "selected_bottom_quartile": bool(point_rank[sel_idx] > m - width),
            "selected_prob_bottom_quartile": float(np.mean(sel_ranks > m - width)),
            "selected_prob_top": float(np.mean(sel_ranks == 1)),
            "selected_rank_p05": int(np.quantile(sel_ranks, 0.05)),
            "selected_rank_p95": int(np.quantile(sel_ranks, 0.95)),
            "cv_holdout_gap": float(cv[sel_idx] - holdout[sel_idx]),
            "regret": float(holdout[sel_idx] - holdout.max()),
            "kendall_tau": {
                "point": tau_point,
                "mean": float(np.mean(tau_boot)),
                "ci_lo": float(np.quantile(tau_boot, 0.025)),
                "ci_hi": float(np.quantile(tau_boot, 0.975)),
            },
            "cv_rank": pdata["cv_rank"],
            "fold_summary": pdata["fold_summary"],
        }

    # Holdout stability: how often is the point-best model actually best?
    top_model = models[int(np.argmax(holdout))]
    top_prob = model_table[top_model]["prob_top"]

    out = {
        "horizon": main["horizon"],
        "meta": main["meta"],
        "n_holdout_days": int(daily.shape[0]),
        "n_models": m,
        "bottom_quartile_width": width,
        "models": models,
        "model_table": model_table,
        "protocols": protocols,
        "holdout_top_model": top_model,
        "holdout_top_model_prob": top_prob,
        "holdout_rank_stability": {
            "prob_point_top_is_bootstrap_top": top_prob,
            "mean_prob_top_of_point_top": top_prob,
        },
    }

    manifest_path = ROOT / "data" / "raw" / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        out["data_manifest"] = {
            key: manifest.get(key)
            for key in ("downloaded_utc", "rows", "close_sha256", "volume_sha256")
        }

    null_path = path.parent / "null.json"
    if null_path.exists():
        null = load_json(null_path)
        null_out = {}
        if isinstance(null, dict) and "rows" in null:
            agg = {}
            for row in null["rows"]:
                for p, pdata in row["protocols"].items():
                    for name in null["models"]:
                        agg.setdefault(p, {}).setdefault(name, []).append(
                            pdata["scores"][name]
                        )
            for p, by_model in agg.items():
                null_out[p] = {
                    name: {
                        "mean": float(np.mean(vals)),
                        "p95": float(np.quantile(vals, 0.95)),
                        "max": float(np.max(vals)),
                    }
                    for name, vals in by_model.items()
                }
        out["null"] = null_out

    inj_path = path.parent / "injections.json"
    if inj_path.exists():
        inj = load_json(inj_path)
        out["injections"] = {
            "scaler_full": {
                "selected": inj["scaler_full"]["purged_kfold"]["selected"],
                "scores": inj["scaler_full"]["purged_kfold"]["scores"],
            },
            "screen_full": {
                "selected": inj["screen_full"]["purged_kfold"]["selected"],
                "scores": inj["screen_full"]["purged_kfold"]["scores"],
                "chosen_features": inj["screen_full"].get("chosen_features"),
            },
            "holdout_ic_screen_full": main.get("holdout_ic_screen_full"),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=str(ROOT / "results" / "real"))
    ap.add_argument("--out", default=str(ROOT / "results" / "summary"))
    ap.add_argument("--block-len", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    root = Path(args.real)
    summary = {}
    for hdir in sorted(
        p for p in root.iterdir() if p.is_dir() and p.name.startswith("h")
    ):
        main_path = hdir / "main.json"
        if not main_path.exists():
            print(f"skip {hdir}: no main.json")
            continue
        summary[hdir.name] = analyse_horizon(
            main_path, block_len=args.block_len, n_boot=args.n_boot
        )
        print(f"{hdir.name}: analysed")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "real_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (out_dir / "real_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "horizon",
                "protocol",
                "selected",
                "selected_cv",
                "selected_holdout_ic",
                "selected_holdout_rank",
                "prob_bottom_quartile",
                "regret",
                "tau_point",
                "tau_lo",
                "tau_hi",
                "cv_holdout_gap",
            ]
        )
        for hname, data in summary.items():
            for p, v in data["protocols"].items():
                w.writerow(
                    [
                        data["horizon"],
                        p,
                        v["selected"],
                        v["selected_cv"],
                        v["selected_holdout_ic"],
                        v["selected_holdout_rank"],
                        v["selected_prob_bottom_quartile"],
                        v["regret"],
                        v["kendall_tau"]["point"],
                        v["kendall_tau"]["ci_lo"],
                        v["kendall_tau"]["ci_hi"],
                        v["cv_holdout_gap"],
                    ]
                )
    print(f"wrote {out_dir / 'real_summary.json'}")


if __name__ == "__main__":
    main()
