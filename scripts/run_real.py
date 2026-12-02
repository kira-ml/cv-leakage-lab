"""Run the real-data protocol benchmark on the ETF panel.

The holdout is evaluated only after the development-sample CV results are
written to disk.  No holdout number is used to choose a model, a feature, or a
protocol setting.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.metrics import mean_ic, rank_desc  # noqa: E402
from cvlab.models import ModelSpec, real_zoo, with_features  # noqa: E402
from cvlab.panel import Panel  # noqa: E402
from cvlab.protocols import fold_summary, make_protocol  # noqa: E402
from cvlab.realdata import (  # noqa: E402
    RealDataConfig,
    block_shuffle_labels,
    build_panel,
    load_raw,
)
from cvlab.runner import (  # noqa: E402
    ALL_PROTOCOLS,
    HEADLINE_PROTOCOLS,
    _jsonable,
    fit_holdout,
    score_protocol,
)

NULL_MODELS = ("ridge_fast_a1", "gbm_deep_all", "gbm_deep_slow")


def _score(
    panel: Panel,
    models: list[ModelSpec],
    protocols: tuple[str, ...],
    horizon: int,
    eval_days: np.ndarray,
    compute_fold_scores: bool = True,
) -> dict:
    out = {}
    for name in protocols:
        folds = make_protocol(
            name,
            panel,
            seed=0,
            horizon=horizon,
            embargo=horizon,
            n_splits=5,
            n_groups=6,
            n_test_groups=2,
            initial_train_frac=0.4,
        )
        res = score_protocol(
            panel,
            folds,
            models,
            eval_days,
            model_seed=0,
            compute_fold_scores=compute_fold_scores,
        )
        scores = res["scores"]
        out[name] = {
            "scores": scores,
            "selected": max(scores, key=scores.get),
            "model_order": [m.name for m in models],
            "cv_rank": rank_desc(np.array([scores[m.name] for m in models])).tolist(),
            "fold_scores": {
                k: [float(v) for v in vals] for k, vals in res["fold_scores"].items()
            },
            "fold_summary": fold_summary(folds, panel),
            "mean_pred_count": res["mean_pred_count"],
        }
    return out


def _scaler_full(panel: Panel) -> Panel:
    scaler = StandardScaler()
    scaler.fit(panel.flat_X)
    X = scaler.transform(panel.flat_X).reshape(panel.T, panel.N, panel.K)
    meta = dict(panel.meta)
    meta["injection"] = "scaler_full"
    return Panel(X, panel.y, panel.feature_names, panel.asset_names, meta)


def _screen_full(
    panel: Panel, models: list[ModelSpec]
) -> tuple[list[ModelSpec], dict[str, list[int]]]:
    y = panel.flat_y_demeaned
    corrs = []
    for k in range(panel.K):
        x = panel.flat_X[:, k]
        corrs.append(abs(float(np.corrcoef(x, y)[0, 1])))
    corrs = np.asarray(corrs)
    screened: list[ModelSpec] = []
    chosen: dict[str, list[int]] = {}
    for spec in models:
        k = len(spec.features)
        top = tuple(int(i) for i in np.argsort(-corrs)[:k])
        chosen[spec.name] = list(top)
        screened.append(with_features(spec, top, "screen_full"))
    return screened, chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=20, choices=[5, 20])
    ap.add_argument("--out", default=str(ROOT / "results" / "real"))
    ap.add_argument("--null-shuffles", type=int, default=10)
    ap.add_argument("--skip-null", action="store_true")
    ap.add_argument("--skip-injections", action="store_true")
    ap.add_argument(
        "--reuse-dev",
        action="store_true",
        help="reuse an existing dev_cv.json instead of recomputing stage 1",
    )
    args = ap.parse_args()

    out_dir = Path(args.out) / f"h{args.horizon}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = RealDataConfig(horizon=args.horizon)
    close, volume = load_raw(cfg)
    panel = build_panel(close, volume, cfg)
    h = args.horizon
    dev_end = int(panel.meta["dev_end"])
    holdout_start = int(panel.meta["holdout_start"])
    holdout_days = np.arange(holdout_start, panel.T)
    dev = panel.slice(0, dev_end)
    eval_days = np.arange(int(round(0.4 * dev_end)), dev_end)
    models = real_zoo(panel.feature_names)

    common = {
        "horizon": h,
        "meta": {
            k: panel.meta[k]
            for k in (
                "first_date",
                "last_date",
                "dev_end",
                "holdout_start",
                "holdout_start_date",
                "data_sha256",
                "survivor_selected",
            )
        },
        "dev_days": int(dev_end),
        "holdout_days": [int(holdout_days[0]), int(holdout_days[-1])],
        "eval_days": [int(eval_days[0]), int(eval_days[-1])],
        "feature_names": list(panel.feature_names),
        "model_order": [m.name for m in models],
    }

    # Stage 1: development-sample CV only.  Reuse a checkpoint when asked so a
    # long null run does not repeat the expensive model fits after an interruption.
    dev_path = out_dir / "dev_cv.json"
    if args.reuse_dev and dev_path.exists():
        dev_blob = json.loads(dev_path.read_text(encoding="utf-8"))
        if int(dev_blob.get("horizon", -1)) != h:
            raise SystemExit(f"dev checkpoint horizon mismatch: {dev_path}")
        dev_results = dev_blob["protocols"]
        print(f"reused {dev_path}")
    else:
        dev_results = _score(dev, models, ALL_PROTOCOLS, h, eval_days)
        with dev_path.open("w", encoding="utf-8") as f:
            json.dump(_jsonable({**common, "protocols": dev_results}), f, indent=2)
        print(f"wrote {dev_path}")

    # Stage 2: null calibration on the development sample.  Write after every
    # shuffle so an interrupted run resumes instead of losing completed work.
    if not args.skip_null:
        null_path = out_dir / "null.json"
        null_models = [m for m in models if m.name in NULL_MODELS]
        null_rows: list[dict] = []
        if null_path.exists():
            prev = json.loads(null_path.read_text(encoding="utf-8"))
            null_rows = list(prev.get("rows", []))
        done = {int(r["shuffle"]) for r in null_rows}
        for shuffle in range(args.null_shuffles):
            if shuffle in done:
                continue
            null_panel = block_shuffle_labels(dev, block_len=h, seed=5000 + shuffle)
            res = _score(
                null_panel,
                null_models,
                HEADLINE_PROTOCOLS,
                h,
                eval_days,
                compute_fold_scores=False,
            )
            null_rows.append({"shuffle": shuffle, "protocols": res})
            null_rows.sort(key=lambda r: int(r["shuffle"]))
            with null_path.open("w", encoding="utf-8") as f:
                json.dump(
                    _jsonable(
                        {"models": [m.name for m in null_models], "rows": null_rows}
                    ),
                    f,
                    indent=2,
                )
            print(f"null shuffle {shuffle + 1}/{args.null_shuffles}", flush=True)
        with null_path.open("w", encoding="utf-8") as f:
            json.dump(
                _jsonable({"models": [m.name for m in null_models], "rows": null_rows}),
                f,
                indent=2,
            )

    # Stage 3: injected leaks on the development sample.
    if not args.skip_injections:
        injections = {}
        scaler_panel = _scaler_full(dev)
        injections["scaler_full"] = _score(
            scaler_panel, models, ("purged_kfold",), h, eval_days
        )
        screened_models, chosen = _screen_full(dev, models)
        injections["screen_full"] = _score(
            dev, screened_models, ("purged_kfold",), h, eval_days
        )
        injections["screen_full"]["chosen_features"] = chosen
        with (out_dir / "injections.json").open("w", encoding="utf-8") as f:
            json.dump(_jsonable(injections), f, indent=2)
        print(f"wrote {out_dir / 'injections.json'}")

    # Stage 4: untouched holdout, common final fit for every model.
    holdout = {}
    daily = {}
    for spec in models:
        ic, d = fit_holdout(panel, spec, dev_end, holdout_days, seed=0)
        holdout[spec.name] = float(ic)
        daily[spec.name] = [float(v) for v in d]
    screened_models, _ = _screen_full(dev, models)
    holdout_screen = {}
    for spec in screened_models:
        ic, _ = fit_holdout(panel, spec, dev_end, holdout_days, seed=0)
        holdout_screen[spec.name] = float(ic)

    result = {
        **common,
        "protocols": dev_results,
        "holdout_ic": holdout,
        "holdout_daily_ic": daily,
        "holdout_ic_screen_full": holdout_screen,
    }
    with (out_dir / "main.json").open("w", encoding="utf-8") as f:
        json.dump(_jsonable(result), f, indent=2)
    print(f"wrote {out_dir / 'main.json'}")
    print("holdout IC:", {k: round(v, 4) for k, v in holdout.items()})


if __name__ == "__main__":
    main()
