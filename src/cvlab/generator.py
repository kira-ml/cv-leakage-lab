"""Synthetic data-generating process.

Design
------
A panel of ``N`` assets and ``T`` days.  Each asset has ``K`` characteristics
that follow independent AR(1) processes; the first ``n_signal`` characteristics
are fast and carry a sparse linear signal, the last five are slow nuisance
characteristics.  Returns have a three-factor cross-section, stochastic
volatility, and a slow idiosyncratic AR(1) component that the candidate models
do not observe.  Labels are ``h``-day forward sums, so adjacent labels share
``h - 1`` return days by construction.

The development window ends ``h`` days before the holdout starts, so no
development label uses a holdout return.  All protocols are evaluated inside
the development window; the holdout is used only by the arbiter.

The DGP is deliberately parsimonious: it is a mechanism test, not a calibrated
market simulator.  What matters is that feature persistence, label overlap, and
model flexibility are separately controlled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .panel import Panel


@dataclass(frozen=True)
class DGPConfig:
    n_assets: int = 80
    n_days: int = 3000
    n_features: int = 10
    n_signal: int = 3
    horizon: int = 20
    dev_frac: float = 0.6
    nuisance_persistence: float = 0.99
    signal_persistence: tuple[float, ...] = (0.2, 0.4, 0.6)
    signal_scale: float = 1e-3
    signal_weights: tuple[float, ...] = (1.0, 0.7, 0.5)
    idio_vol: float = 0.01
    factor_vol: float = 0.008
    n_factors: int = 3
    vol_persistence: float = 0.95
    vol_of_vol: float = 0.20
    slow_ar: float = 0.95
    slow_ar_weight: float = 0.15
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_signal < 1 or self.n_signal > self.n_features:
            raise ValueError("n_signal must be in [1, n_features]")
        if self.n_features < self.n_signal + 6:
            raise ValueError("need at least 5 slow nuisance features")
        if len(self.signal_persistence) != self.n_signal:
            raise ValueError("signal_persistence length must equal n_signal")
        if len(self.signal_weights) != self.n_signal:
            raise ValueError("signal_weights length must equal n_signal")
        if not 0.0 < self.dev_frac < 1.0:
            raise ValueError("dev_frac must be in (0, 1)")
        if not 0.0 <= self.slow_ar < 1.0:
            raise ValueError("slow_ar must be in [0, 1)")
        if not 0.0 <= self.slow_ar_weight < 1.0:
            raise ValueError("slow_ar_weight must be in [0, 1)")


def _cross_sectional_zscore(x: np.ndarray) -> np.ndarray:
    """Standardize each day's cross-section, feature by feature."""
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    return (x - mean) / std


def _ar1_panel(
    rng: np.random.Generator,
    n_days: int,
    n_assets: int,
    rho: np.ndarray,
) -> np.ndarray:
    n_features = rho.size
    x = np.empty((n_days, n_assets, n_features), dtype=np.float64)
    x[0] = rng.normal(size=(n_assets, n_features))
    innovation = np.sqrt(1.0 - rho**2)
    for t in range(1, n_days):
        x[t] = rho * x[t - 1] + innovation * rng.normal(size=(n_assets, n_features))
    return x


def _log_vol_panel(
    rng: np.random.Generator,
    n_days: int,
    n_assets: int,
    persistence: float,
    vol_of_vol: float,
) -> np.ndarray:
    logv = np.empty((n_days, n_assets), dtype=np.float64)
    logv[0] = rng.normal(0.0, vol_of_vol, size=n_assets)
    innovation = vol_of_vol * np.sqrt(1.0 - persistence**2)
    for t in range(1, n_days):
        logv[t] = persistence * logv[t - 1] + innovation * rng.normal(size=n_assets)
    return logv


def _slow_ar_panel(
    rng: np.random.Generator,
    n_days: int,
    n_assets: int,
    persistence: float,
    scale: float,
) -> np.ndarray:
    u = np.empty((n_days, n_assets), dtype=np.float64)
    u[0] = rng.normal(0.0, scale, size=n_assets)
    innovation = scale * np.sqrt(1.0 - persistence**2)
    for t in range(1, n_days):
        u[t] = persistence * u[t - 1] + innovation * rng.normal(size=n_assets)
    return u


def _label_autocorr(
    y: np.ndarray, lags: tuple[int, ...], max_days: int | None = None
) -> dict[str, float]:
    """Average cross-sectional correlation of labels at selected lags."""
    T = y.shape[0] if max_days is None else min(y.shape[0], max_days)
    out: dict[str, float] = {}
    for lag in lags:
        vals = []
        for t in range(T - lag):
            a = y[t]
            b = y[t + lag]
            mask = np.isfinite(a) & np.isfinite(b)
            if mask.sum() < 10:
                continue
            a = a[mask] - a[mask].mean()
            b = b[mask] - b[mask].mean()
            denom = np.sqrt((a * a).sum() * (b * b).sum())
            if denom > 0:
                vals.append(float((a * b).sum() / denom))
        out[str(lag)] = float(np.mean(vals)) if vals else float("nan")
    return out


def make_dgp(
    seed: int, horizon: int, nuisance_persistence: float, **overrides
) -> DGPConfig:
    """Named regime constructor used by the experiment runner."""
    params = dict(
        seed=seed,
        horizon=horizon,
        nuisance_persistence=nuisance_persistence,
    )
    params.update(overrides)
    return DGPConfig(**params)


def simulate(cfg: DGPConfig) -> Panel:
    rng = np.random.default_rng(cfg.seed)
    T, N, K = cfg.n_days, cfg.n_assets, cfg.n_features
    h = cfg.horizon
    if T <= 2 * h + 100:
        raise ValueError("n_days too short for the requested horizon")

    n_mid = K - cfg.n_signal - 5
    if n_mid < 0:
        raise ValueError("feature layout requires K >= n_signal + 5")
    rho = np.concatenate(
        [
            np.asarray(cfg.signal_persistence, dtype=float),
            np.full(n_mid, 0.2),
            np.full(5, cfg.nuisance_persistence),
        ]
    )
    if rho.size != K:
        raise ValueError("persistence vector does not match K")

    x = _ar1_panel(rng, T, N, rho)
    x = _cross_sectional_zscore(x)

    logv = _log_vol_panel(rng, T, N, cfg.vol_persistence, cfg.vol_of_vol)
    sigma = cfg.idio_vol * np.exp(logv - 0.5 * cfg.vol_of_vol**2)

    slow = _slow_ar_panel(
        rng,
        T,
        N,
        cfg.slow_ar,
        cfg.idio_vol * cfg.slow_ar_weight,
    )
    idio = sigma * np.sqrt(1.0 - cfg.slow_ar_weight**2) * rng.normal(size=(T, N)) + slow

    loadings = rng.normal(size=(N, cfg.n_factors)) / np.sqrt(cfg.n_factors)
    factors = rng.normal(0.0, cfg.factor_vol, size=(T, cfg.n_factors))
    common = factors @ loadings.T

    weights = np.asarray(cfg.signal_weights, dtype=float)
    alpha = cfg.signal_scale * (x[:, :, : cfg.n_signal] @ weights)

    r = np.empty((T, N), dtype=np.float64)
    r[0] = common[0] + idio[0]
    r[1:] = alpha[:-1] + common[1:] + idio[1:]

    y = np.full((T, N), np.nan, dtype=np.float64)
    # Vectorized h-day forward sum.
    csum = np.vstack([np.zeros((1, N)), np.cumsum(r, axis=0)])
    y[: T - h] = csum[h + 1 :] - csum[1 : T - h + 1]

    dev_end = int(round(cfg.dev_frac * T)) - h
    holdout_start = int(round(cfg.dev_frac * T))
    if dev_end <= h + 50:
        raise ValueError("development window too short")

    signal_features = tuple(range(cfg.n_signal))
    fast_features = tuple(range(cfg.n_signal))
    slow_features = tuple(range(K - 5, K))
    all_features = tuple(range(K))
    names = tuple(
        [f"fast_sig_{i:02d}" for i in range(cfg.n_signal)]
        + [f"fast_nuis_{i:02d}" for i in range(n_mid)]
        + [f"slow_nuis_{i:02d}" for i in range(5)]
    )
    if len(names) != K:
        raise ValueError("feature naming mismatch")

    # Diagnostic: same-day alpha has no look-ahead and is a lower bound on the
    # information available to a linear model.
    diag_ic = []
    for t in range(dev_end):
        mask = np.isfinite(y[t])
        if mask.sum() < 10:
            continue
        a = alpha[t][mask]
        b = y[t][mask]
        a = a - a.mean()
        b = b - b.mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum())
        if denom > 0:
            diag_ic.append(float((a * b).sum() / denom))

    # Best linear predictor that uses only x_t: sum the expected alpha over the
    # h-day label window.  This is the oracle the flexible models are trying to
    # approximate, and it calibrates the signal-to-noise ratio.
    rho_signal = np.asarray(cfg.signal_persistence, dtype=float)
    decay = np.where(
        rho_signal < 1.0,
        (1.0 - rho_signal**h) / (1.0 - rho_signal),
        float(h),
    )
    beta_oracle = cfg.signal_scale * weights * decay
    oracle_pred = x[:, :, : cfg.n_signal] @ beta_oracle
    oracle_ic = []
    for t in range(dev_end):
        mask = np.isfinite(y[t])
        if mask.sum() < 10:
            continue
        a = oracle_pred[t][mask]
        b = y[t][mask]
        a = a - a.mean()
        b = b - b.mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum())
        if denom > 0:
            oracle_ic.append(float((a * b).sum() / denom))

    meta = {
        "seed": cfg.seed,
        "horizon": h,
        "nuisance_persistence": cfg.nuisance_persistence,
        "dev_end": dev_end,
        "holdout_start": holdout_start,
        "signal_features": signal_features,
        "fast_features": fast_features,
        "slow_features": slow_features,
        "all_features": all_features,
        "rho": rho.tolist(),
        "same_day_alpha_ic_dev": float(np.mean(diag_ic)) if diag_ic else 0.0,
        "oracle_linear_ic_dev": float(np.mean(oracle_ic)) if oracle_ic else 0.0,
        "label_autocorr": _label_autocorr(y, (1, max(2, h // 2), h, 2 * h)),
        "realized_ann_vol": float(np.nanstd(r) * np.sqrt(252)),
        "returns": r,
    }

    return Panel(
        X=x,
        y=y,
        feature_names=names,
        asset_names=tuple(f"asset_{i:03d}" for i in range(N)),
        meta=meta,
    )
