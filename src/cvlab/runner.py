"""Experiment runner for the synthetic track."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .generator import DGPConfig, simulate
from .metrics import mean_ic, rank_desc
from .models import ModelSpec, standard_zoo
from .panel import Panel
from .protocols import fold_summary, make_protocol

HEADLINE_PROTOCOLS = ("naive_kfold", "walk_forward", "purged_kfold", "cpcv")
ABLATION_PROTOCOLS = ("naive_day_kfold", "walk_forward_purged")
ALL_PROTOCOLS = HEADLINE_PROTOCOLS + ABLATION_PROTOCOLS


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def protocol_folds(
    panel: Panel,
    name: str,
    horizon: int,
    embargo: int,
    seed: int,
    n_splits: int = 5,
    n_groups: int = 6,
    n_test_groups: int = 2,
    initial_train_frac: float = 0.4,
):
    return make_protocol(
        name,
        panel,
        seed=seed,
        horizon=horizon,
        embargo=embargo,
        n_splits=n_splits,
        n_groups=n_groups,
        n_test_groups=n_test_groups,
        initial_train_frac=initial_train_frac,
    )


def score_protocol(
    panel: Panel,
    folds,
    models: Iterable[ModelSpec],
    eval_days: np.ndarray,
    model_seed: int = 0,
    min_fold_assets: int = 5,
    compute_fold_scores: bool = False,
) -> dict:
    """Pooled out-of-fold prediction score.

    Each row is predicted by every fold in which it is a test row.  Naive
    k-fold and the day-block protocols therefore produce one prediction per
    row; CPCV produces ``C(n_groups - 1, n_test_groups - 1)`` predictions per
    row, which are averaged.  The score is the mean daily cross-sectional rank
    IC on the common evaluation days.
    """
    T, N = panel.T, panel.N
    models = list(models)
    pred_sum: dict[str, np.ndarray] = {
        m.name: np.zeros((T, N), dtype=np.float64) for m in models
    }
    pred_count: dict[str, np.ndarray] = {
        m.name: np.zeros((T, N), dtype=np.float64) for m in models
    }
    fold_scores: dict[str, list[float]] = {m.name: [] for m in models}

    for fold in folds:
        X_train = panel.flat_X[fold.train_rows]
        y_train = panel.flat_y_demeaned[fold.train_rows]
        ok = np.isfinite(y_train)
        X_train = X_train[ok]
        y_train = y_train[ok]
        X_test = panel.flat_X[fold.test_rows]

        for spec in models:
            pred = spec.fit_predict(X_train, y_train, X_test, seed=model_seed)
            pred_sum[spec.name].ravel()[fold.test_rows] += pred
            pred_count[spec.name].ravel()[fold.test_rows] += 1.0

            if compute_fold_scores and min_fold_assets > 0:
                tmp = np.full((T, N), np.nan, dtype=np.float64)
                tmp.ravel()[fold.test_rows] = pred
                ic, _ = mean_ic(
                    tmp[fold.test_days],
                    panel.y[fold.test_days],
                    min_assets=min_fold_assets,
                )
                fold_scores[spec.name].append(ic)

    pred: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}
    daily: dict[str, np.ndarray] = {}
    for spec in models:
        p = np.divide(
            pred_sum[spec.name],
            pred_count[spec.name],
            out=np.full((T, N), np.nan, dtype=np.float64),
            where=pred_count[spec.name] > 0,
        )
        pred[spec.name] = p
        ic, d = mean_ic(p[eval_days], panel.y[eval_days], min_assets=10)
        scores[spec.name] = float(ic)
        daily[spec.name] = d

    mean_pred_count = float(
        np.mean([pred_count[m.name][eval_days].mean() for m in models])
    )
    return {
        "scores": scores,
        "fold_scores": fold_scores,
        "pred": pred,
        "daily": daily,
        "pred_count": pred_count,
        "mean_pred_count": mean_pred_count,
        "fold_summary": fold_summary(folds, panel),
    }


def fit_holdout(
    panel: Panel,
    spec: ModelSpec,
    dev_end: int,
    holdout_days: np.ndarray,
    seed: int,
) -> tuple[float, np.ndarray]:
    """Common final fit on the development window, scored on the holdout."""
    train_days = np.arange(dev_end)
    train_rows = panel.rows_for_days(train_days)
    X_train = panel.flat_X[train_rows]
    y_train = panel.flat_y_demeaned[train_rows]
    ok = np.isfinite(y_train)
    pred = spec.fit_predict(X_train[ok], y_train[ok], panel.flat_X, seed=seed)
    pred_mat = pred.reshape(panel.T, panel.N)
    ic, daily = mean_ic(pred_mat[holdout_days], panel.y[holdout_days], min_assets=10)
    return float(ic), daily


def run_seed(
    cfg: DGPConfig,
    protocols: tuple[str, ...] = ALL_PROTOCOLS,
    embargo_multiplier: float = 1.0,
    signal_scale_override: float | None = None,
) -> dict:
    """One synthetic replication: generate a path, run every protocol, fit holdout."""
    if signal_scale_override is not None:
        cfg = DGPConfig(**{**asdict(cfg), "signal_scale": signal_scale_override})
    t0 = time.perf_counter()
    panel = simulate(cfg)
    h = cfg.horizon
    dev_end = int(panel.meta["dev_end"])
    holdout_start = int(panel.meta["holdout_start"])
    holdout_days = np.arange(holdout_start, panel.T - h)
    dev_panel = panel.slice(0, dev_end)

    models = standard_zoo(
        tuple(panel.meta["fast_features"]),
        tuple(panel.meta["slow_features"]),
        tuple(panel.meta["all_features"]),
    )
    eval_start = int(round(0.4 * dev_end))
    eval_days = np.arange(eval_start, dev_end)
    embargo = max(1, int(round(embargo_multiplier * h)))

    out: dict[str, Any] = {
        "regime": {
            "horizon": h,
            "nuisance_persistence": cfg.nuisance_persistence,
            "signal_scale": cfg.signal_scale,
            "n_days": cfg.n_days,
            "n_assets": cfg.n_assets,
            "dev_end": dev_end,
            "holdout_start": holdout_start,
            "holdout_days": [int(holdout_days[0]), int(holdout_days[-1])],
            "eval_days": [int(eval_days[0]), int(eval_days[-1])],
            "same_day_alpha_ic_dev": panel.meta["same_day_alpha_ic_dev"],
            "label_autocorr": panel.meta["label_autocorr"],
            "realized_ann_vol": panel.meta["realized_ann_vol"],
        },
        "seed": int(cfg.seed),
        "protocols": {},
        "holdout_ic": {},
    }

    for name in protocols:
        split_seed = cfg.seed + 10_000
        folds = protocol_folds(
            dev_panel,
            name,
            horizon=h,
            embargo=embargo,
            seed=split_seed,
        )
        res = score_protocol(
            dev_panel,
            folds,
            models,
            eval_days,
            model_seed=cfg.seed,
        )
        scores = res["scores"]
        selected = max(scores, key=scores.get)
        out["protocols"][name] = {
            "scores": scores,
            "selected": selected,
            "cv_rank": rank_desc(np.array([scores[m.name] for m in models])).tolist(),
            "model_order": [m.name for m in models],
            "fold_scores": {
                k: [float(v) for v in vals] for k, vals in res["fold_scores"].items()
            },
            "fold_summary": res["fold_summary"],
            "mean_pred_count": res["mean_pred_count"],
        }

    for spec in models:
        ic, _ = fit_holdout(panel, spec, dev_end, holdout_days, cfg.seed)
        out["holdout_ic"][spec.name] = ic

    out["elapsed_sec"] = float(time.perf_counter() - t0)
    return _jsonable(out)


def run_truth_seed(cfg: DGPConfig) -> dict:
    """Independent draw used only for the population truth ranking.

    Truth paths are deliberately disjoint from the paths used for protocol
    selection.  Using the same paths would let the selected model's own
    holdout contribute to the ranking it is judged against.
    """
    t0 = time.perf_counter()
    panel = simulate(cfg)
    h = cfg.horizon
    dev_end = int(panel.meta["dev_end"])
    holdout_start = int(panel.meta["holdout_start"])
    holdout_days = np.arange(holdout_start, panel.T - h)
    models = standard_zoo(
        tuple(panel.meta["fast_features"]),
        tuple(panel.meta["slow_features"]),
        tuple(panel.meta["all_features"]),
    )
    out: dict[str, Any] = {
        "seed": int(cfg.seed),
        "regime": {
            "horizon": h,
            "nuisance_persistence": cfg.nuisance_persistence,
            "signal_scale": cfg.signal_scale,
            "n_days": cfg.n_days,
            "n_assets": cfg.n_assets,
            "dev_end": dev_end,
            "holdout_start": holdout_start,
            "holdout_days": [int(holdout_days[0]), int(holdout_days[-1])],
            "same_day_alpha_ic_dev": panel.meta["same_day_alpha_ic_dev"],
            "label_autocorr": panel.meta["label_autocorr"],
        },
        "holdout_ic": {},
    }
    for spec in models:
        ic, _ = fit_holdout(panel, spec, dev_end, holdout_days, cfg.seed)
        out["holdout_ic"][spec.name] = ic
    out["elapsed_sec"] = float(time.perf_counter() - t0)
    return _jsonable(out)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=True)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
