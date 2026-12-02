"""Evaluation metrics.

The primary score is the mean daily cross-sectional rank IC.  It is scale-free
(so a model is not rewarded for the variance of its forecasts), it is the
metric equity practitioners actually rank models on, and it is well defined
for the overlapping-label panel used here.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, rankdata


def daily_cross_sectional_ic(
    pred: np.ndarray,
    y: np.ndarray,
    min_assets: int = 10,
    method: str = "spearman",
) -> np.ndarray:
    """Per-day cross-sectional IC between ``pred`` and ``y``.

    ``pred`` and ``y`` are ``(T, N)``.  Days with fewer than ``min_assets``
    finite pairs, or with a constant cross-section, return ``NaN``.
    """
    if pred.shape != y.shape or pred.ndim != 2:
        raise ValueError("pred and y must be the same (T, N) shape")
    if method not in {"spearman", "pearson"}:
        raise ValueError("method must be 'spearman' or 'pearson'")

    out = np.full(pred.shape[0], np.nan)
    for t in range(pred.shape[0]):
        mask = np.isfinite(pred[t]) & np.isfinite(y[t])
        n = int(mask.sum())
        if n < min_assets:
            continue
        a = pred[t][mask]
        b = y[t][mask]
        if method == "spearman":
            a = rankdata(a)
            b = rankdata(b)
        if np.std(a) == 0.0 or np.std(b) == 0.0:
            continue
        out[t] = float(np.corrcoef(a, b)[0, 1])
    return out


def mean_ic(
    pred: np.ndarray,
    y: np.ndarray,
    days: np.ndarray | None = None,
    min_assets: int = 10,
) -> tuple[float, np.ndarray]:
    """Mean daily cross-sectional IC over ``days`` and the daily series."""
    if days is not None:
        pred = pred[np.asarray(days, dtype=int)]
        y = y[np.asarray(days, dtype=int)]
    ics = daily_cross_sectional_ic(pred, y, min_assets=min_assets)
    if np.isfinite(ics).sum() == 0:
        return float("nan"), ics
    return float(np.nanmean(ics)), ics


def rank_desc(scores: np.ndarray) -> np.ndarray:
    """Rank 1 = best (highest score).  NaN scores rank last."""
    scores = np.asarray(scores, dtype=float)
    if np.isnan(scores).any():
        scores = np.where(np.isfinite(scores), scores, -np.inf)
    return rankdata(-scores, method="ordinal").astype(int)


def kendall_rank_tau(scores: np.ndarray, truth: np.ndarray) -> float:
    """Kendall tau between a protocol score vector and a truth score vector."""
    tau, _ = kendalltau(scores, truth)
    return float(tau)


def bottom_quartile_mask(rank: int, n_models: int) -> bool:
    """True when a 1-based rank falls in the bottom quartile."""
    width = max(1, n_models // 4)
    return rank > n_models - width


def bootstrap_ci(
    values: np.ndarray,
    stat=np.mean,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for a statistic over independent replicates."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    stats = np.asarray([stat(values[i]) for i in idx])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(stat(values)), float(lo), float(hi)


def block_bootstrap_indices(
    n_days: int,
    block_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Circular block bootstrap day indices, preserving local dependence."""
    if block_len < 1:
        raise ValueError("block_len must be >= 1")
    n_blocks = int(np.ceil(n_days / block_len))
    starts = rng.integers(0, n_days, size=n_blocks)
    idx = (starts[:, None] + np.arange(block_len)[None, :]) % n_days
    return idx.ravel()[:n_days]


def block_bootstrap_means(
    daily_matrix: np.ndarray,
    block_len: int,
    n_boot: int = 2_000,
    seed: int = 0,
) -> np.ndarray:
    """Bootstrap mean of each column of a (days, models) daily metric matrix."""
    daily_matrix = np.asarray(daily_matrix, dtype=float)
    if daily_matrix.ndim != 2:
        raise ValueError("daily_matrix must be (days, models)")
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, daily_matrix.shape[1]), dtype=float)
    for b in range(n_boot):
        idx = block_bootstrap_indices(daily_matrix.shape[0], block_len, rng)
        sample = daily_matrix[idx]
        out[b] = np.nanmean(sample, axis=0)
    return out


def paired_mean_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap CI for mean(a - b) with paired replicates."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(diff, n_boot=n_boot, alpha=alpha, seed=seed)
