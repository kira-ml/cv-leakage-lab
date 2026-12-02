"""Sensitivity, null calibration, and injected-leakage runs.

Kept out of the frozen main runner so the confirmatory source hash stays
stable.  Every function here uses the same scoring and model code as the main
benchmark.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

import numpy as np
from sklearn.preprocessing import StandardScaler

from .generator import DGPConfig, simulate
from .models import ModelSpec, standard_zoo, with_features
from .panel import Panel
from .protocols import fold_summary, make_protocol, purged_kfold
from .runner import fit_holdout, score_protocol


def apply_full_scaler(panel: Panel) -> Panel:
    """Fit the scaler on every development row, test folds included."""
    scaler = StandardScaler().fit(panel.flat_X)
    X = scaler.transform(panel.flat_X).reshape(panel.T, panel.N, panel.K)
    meta = dict(panel.meta)
    meta["injection"] = "scaler_full"
    return Panel(X, panel.y, panel.feature_names, panel.asset_names, meta)


def screen_features(
    panel: Panel, models: Iterable[ModelSpec]
) -> tuple[list[ModelSpec], dict[str, list[int]]]:
    """Select top-k features by full-sample absolute correlation with the label."""
    y = panel.flat_y_demeaned
    corrs = np.array(
        [abs(float(np.corrcoef(panel.flat_X[:, k], y)[0, 1])) for k in range(panel.K)]
    )
    screened: list[ModelSpec] = []
    chosen: dict[str, list[int]] = {}
    for spec in models:
        top = tuple(int(i) for i in np.argsort(-corrs)[: len(spec.features)])
        chosen[spec.name] = list(top)
        screened.append(with_features(spec, top, "screen_full"))
    return screened, chosen


def purged_grid_scores(
    panel: Panel,
    models: list[ModelSpec],
    eval_days: np.ndarray,
    grid: list[tuple[int, int]],
    seed: int,
    n_splits: int = 5,
) -> dict:
    out = {}
    for purge, embargo in grid:
        key = f"p{purge}_e{embargo}"
        folds = purged_kfold(panel, n_splits=n_splits, horizon=purge, embargo=embargo)
        res = score_protocol(
            panel,
            folds,
            models,
            eval_days,
            model_seed=seed,
            compute_fold_scores=False,
        )
        scores = res["scores"]
        out[key] = {
            "purge": int(purge),
            "embargo": int(embargo),
            "scores": scores,
            "selected": max(scores, key=scores.get),
            "fold_summary": fold_summary(folds, panel),
        }
    return out


def _prep(cfg: DGPConfig, signal_scale: float | None = None):
    if signal_scale is not None:
        cfg = DGPConfig(**{**asdict(cfg), "signal_scale": signal_scale})
    panel = simulate(cfg)
    h = cfg.horizon
    dev_end = int(panel.meta["dev_end"])
    holdout_start = int(panel.meta["holdout_start"])
    dev = panel.slice(0, dev_end)
    eval_days = np.arange(int(round(0.4 * dev_end)), dev_end)
    holdout_days = np.arange(holdout_start, panel.T - h)
    models = standard_zoo(
        tuple(panel.meta["fast_features"]),
        tuple(panel.meta["slow_features"]),
        tuple(panel.meta["all_features"]),
    )
    return cfg, panel, dev, eval_days, holdout_days, models


def run_sensitivity_seed(
    cfg: DGPConfig,
    grid: list[tuple[int, int]],
) -> dict:
    _, panel, dev, eval_days, _, models = _prep(cfg)
    cells = purged_grid_scores(dev, models, eval_days, grid, seed=cfg.seed)
    return {
        "seed": int(cfg.seed),
        "horizon": cfg.horizon,
        "nuisance_persistence": cfg.nuisance_persistence,
        "cells": cells,
        "model_order": [m.name for m in models],
    }


def run_injection_seed(cfg: DGPConfig, signal_scale: float | None = None) -> dict:
    cfg, panel, dev, eval_days, holdout_days, models = _prep(
        cfg, signal_scale=signal_scale
    )
    seed = cfg.seed
    out = {
        "seed": int(seed),
        "horizon": cfg.horizon,
        "nuisance_persistence": cfg.nuisance_persistence,
        "signal_scale": cfg.signal_scale,
        "model_order": [m.name for m in models],
        "variants": {},
    }

    def _purged(panel_: Panel, models_: list[ModelSpec]) -> dict:
        folds = purged_kfold(
            panel_, n_splits=5, horizon=cfg.horizon, embargo=cfg.horizon
        )
        res = score_protocol(panel_, folds, models_, eval_days, model_seed=seed)
        scores = res["scores"]
        return {
            "scores": scores,
            "selected": max(scores, key=scores.get),
            "fold_summary": fold_summary(folds, panel_),
        }

    out["variants"]["baseline"] = _purged(dev, models)
    out["variants"]["scaler_full"] = _purged(apply_full_scaler(dev), models)
    screened, chosen = screen_features(dev, models)
    out["variants"]["screen_full"] = _purged(dev, screened)
    out["variants"]["screen_full"]["chosen_features"] = chosen

    # Same-path holdout check for detectability.  The scaler is fit on the
    # development sample only; the holdout is transformed, never used to fit.
    dev_end = int(panel.meta["dev_end"])
    scaler = StandardScaler().fit(dev.flat_X)
    X_hold = scaler.transform(panel.flat_X).reshape(panel.T, panel.N, panel.K)
    panel_scaled = Panel(
        X_hold,
        panel.y,
        panel.feature_names,
        panel.asset_names,
        dict(panel.meta),
    )
    for variant, specs in (
        ("baseline", models),
        ("scaler_full", models),
        ("screen_full", screened),
    ):
        panel_for_fit = panel_scaled if variant == "scaler_full" else panel
        ic = {}
        for spec in specs:
            value, _ = fit_holdout(
                panel_for_fit, spec, dev_end, holdout_days, seed=seed
            )
            ic[spec.name] = float(value)
        out["variants"][variant]["holdout_ic"] = ic
    return out
