"""Exploratory capacity dose-response for the leak-prone slow-feature GBM.

Not part of the pre-registered confirmatory test.  It checks whether the naive
CV inflation increases with model capacity, as the memorisation mechanism
predicts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.generator import DGPConfig, simulate  # noqa: E402
from cvlab.models import ModelSpec  # noqa: E402
from cvlab.protocols import make_protocol  # noqa: E402
from cvlab.runner import _jsonable, fit_holdout, score_protocol  # noqa: E402

VARIANTS = {
    "depth2_leaf100": dict(max_depth=2, min_samples_leaf=100),
    "depth4_leaf50": dict(max_depth=4, min_samples_leaf=50),
    "depth8_leaf20": dict(max_depth=8, min_samples_leaf=20),
}


def _run(seed: int) -> dict:
    panel = simulate(DGPConfig(seed=seed, horizon=20, nuisance_persistence=0.99))
    h = 20
    dev_end = int(panel.meta["dev_end"])
    holdout_start = int(panel.meta["holdout_start"])
    dev = panel.slice(0, dev_end)
    holdout_days = np.arange(holdout_start, panel.T - h)
    eval_days = np.arange(int(round(0.4 * dev_end)), dev_end)
    slow = tuple(panel.meta["slow_features"])
    out = {"seed": seed, "variants": {}}
    for name, params in VARIANTS.items():
        spec = ModelSpec(
            name,
            slow,
            "gbm",
            {
                "max_bins": 32,
                "learning_rate": 0.08,
                "early_stopping": False,
                "max_iter": 100,
                "l2_regularization": 1.0,
                **params,
            },
        )
        row = {"params": params}
        for protocol in ("naive_kfold", "purged_kfold"):
            folds = make_protocol(
                protocol,
                dev,
                seed=seed + 10_000,
                horizon=h,
                embargo=h,
                n_splits=5,
            )
            res = score_protocol(dev, folds, [spec], eval_days, model_seed=seed)
            row[protocol] = res["scores"][name]
        ic, _ = fit_holdout(panel, spec, dev_end, holdout_days, seed=seed)
        row["holdout_ic"] = float(ic)
        row["naive_gap"] = float(row["naive_kfold"] - ic)
        row["purged_gap"] = float(row["purged_kfold"] - ic)
        out["variants"][name] = row
    return _jsonable(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--start", type=int, default=1100)
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic" / "capacity"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(args.start, args.start + args.seeds):
        row = _run(seed)
        rows.append(row)
        (out_dir / f"seed_{seed}.json").write_text(
            json.dumps(row, indent=2), encoding="utf-8"
        )
        print(f"seed {seed}: {row['variants']}", flush=True)

    summary = {}
    for name in VARIANTS:
        naive = np.array([r["variants"][name]["naive_kfold"] for r in rows])
        purged = np.array([r["variants"][name]["purged_kfold"] for r in rows])
        hold = np.array([r["variants"][name]["holdout_ic"] for r in rows])
        summary[name] = {
            "naive_cv_mean": float(naive.mean()),
            "purged_cv_mean": float(purged.mean()),
            "holdout_mean": float(hold.mean()),
            "naive_gap_mean": float((naive - hold).mean()),
            "purged_gap_mean": float((purged - hold).mean()),
            "n": len(rows),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
