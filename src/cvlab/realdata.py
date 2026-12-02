"""Real-data panel: point-in-time ETF characteristics and h-day labels.

The universe is a fixed list of currently listed US ETFs.  That is a
survivor-selected sample; it is disclosed and not corrected.  All features are
computed from data available at the close of day t.  The label uses returns
after t.  The development/holdout boundary is purged by the label horizon.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .panel import Panel

TICKERS = (
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "EFA",
    "EEM",
    "VGK",
    "EWJ",
    "FXI",
    "ILF",
    "XLF",
    "XLK",
    "XLE",
    "XLV",
    "XLI",
    "XLP",
    "XLY",
    "XLU",
    "XLB",
    "VNQ",
    "TLT",
    "IEF",
    "LQD",
    "HYG",
    "GLD",
    "SLV",
    "USO",
    "UUP",
    "IYR",
    "XME",
)

FEATURE_NAMES = (
    "rev_1",
    "mom_5",
    "mom_20",
    "mom_60",
    "mom_120",
    "mom_250",
    "vol_20",
    "vol_60",
    "volume_z_20",
    "beta_60",
)

FAST_FEATURES = ("rev_1", "mom_5", "mom_20")
SLOW_FEATURES = ("mom_120", "mom_250", "vol_20", "vol_60", "beta_60")


@dataclass(frozen=True)
class RealDataConfig:
    start: str = "2007-01-01"
    end: str = "2025-01-01"
    dev_start: str = "2009-01-01"
    holdout_start: str = "2022-01-03"
    horizon: int = 20
    raw_dir: str = "data/raw"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def fetch_raw(cfg: RealDataConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download adjusted close and volume, cache to parquet, write manifest."""
    import yfinance as yf

    raw_dir = Path(cfg.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    close_path = raw_dir / "etf_close.parquet"
    volume_path = raw_dir / "etf_volume.parquet"
    manifest_path = raw_dir / "manifest.json"

    if close_path.exists() and volume_path.exists():
        return pd.read_parquet(close_path), pd.read_parquet(volume_path)

    data = yf.download(
        list(TICKERS),
        start=cfg.start,
        end=cfg.end,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    if data.empty:
        raise RuntimeError("yfinance returned no data")
    close = data["Close"].copy()
    volume = data["Volume"].copy()
    close = close.reindex(columns=list(TICKERS)).sort_index()
    volume = volume.reindex(columns=list(TICKERS)).sort_index()
    close.to_parquet(close_path)
    volume.to_parquet(volume_path)
    manifest = {
        "source": "Yahoo Finance via yfinance",
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "tickers": list(TICKERS),
        "start": cfg.start,
        "end": cfg.end,
        "rows": int(close.shape[0]),
        "close_sha256": _sha256_file(close_path),
        "volume_sha256": _sha256_file(volume_path),
        "auto_adjust": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return close, volume


def load_raw(cfg: RealDataConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir = Path(cfg.raw_dir)
    close_path = raw_dir / "etf_close.parquet"
    volume_path = raw_dir / "etf_volume.parquet"
    if not (close_path.exists() and volume_path.exists()):
        return fetch_raw(cfg)
    return pd.read_parquet(close_path), pd.read_parquet(volume_path)


def cross_sectional_zscore(df: pd.DataFrame, clip: float = 0.01) -> pd.DataFrame:
    """Robust cross-sectional z-score using only the same day's cross-section."""
    lo = df.quantile(clip, axis=1)
    hi = df.quantile(1.0 - clip, axis=1)
    clipped = df.clip(lower=lo, upper=hi, axis=0)
    mean = clipped.mean(axis=1)
    std = clipped.std(axis=1)
    std = std.where(std > 1e-12, 1.0)
    return clipped.sub(mean, axis=0).div(std, axis=0)


def compute_features(
    close: pd.DataFrame, volume: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    rets = close.pct_change(fill_method=None)
    feats: dict[str, pd.DataFrame] = {"rev_1": -rets}
    for k in (5, 20, 60, 120, 250):
        feats[f"mom_{k}"] = close / close.shift(k) - 1.0
    for k in (20, 60):
        feats[f"vol_{k}"] = rets.rolling(k).std()
    feats["volume_z_20"] = np.log(volume.div(volume.rolling(20).mean()))
    spy = rets["SPY"]
    beta = rets.rolling(60).cov(spy).div(spy.rolling(60).var(), axis=0)
    feats["beta_60"] = beta
    return {k: cross_sectional_zscore(v) for k, v in feats.items()}


def build_panel(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    cfg: RealDataConfig,
) -> Panel:
    close = close.reindex(columns=list(TICKERS)).sort_index()
    volume = volume.reindex(columns=list(TICKERS)).sort_index()
    common = close.index.intersection(volume.index)
    close = close.loc[common]
    volume = volume.loc[common]

    feats = compute_features(close, volume)
    X_full = np.stack(
        [feats[name].to_numpy(dtype=float) for name in FEATURE_NAMES], axis=2
    )
    y_full = (close.shift(-cfg.horizon) / close - 1.0).to_numpy(dtype=float)

    finite_x = np.isfinite(X_full).all(axis=(1, 2))
    finite_y = np.isfinite(y_full).all(axis=1)
    dates = close.index
    in_dev_start = dates >= pd.Timestamp(cfg.dev_start)
    valid = finite_x & finite_y & in_dev_start
    if valid.sum() < 300:
        raise ValueError("not enough valid real-data days")

    # Keep the longest contiguous valid run.
    idx = np.flatnonzero(valid)
    splits = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    idx = max(splits, key=len)
    start, stop = int(idx[0]), int(idx[-1]) + 1

    X = X_full[start:stop]
    y = y_full[start:stop]
    dates = dates[start:stop]

    holdout_idx = int(np.searchsorted(dates.values, np.datetime64(cfg.holdout_start)))
    dev_end = holdout_idx - cfg.horizon
    if dev_end <= 300:
        raise ValueError("development window too short")
    holdout_days = np.arange(holdout_idx, len(dates))
    if holdout_days.size <= 2 * cfg.horizon:
        raise ValueError("holdout too short")

    raw_dir = Path(cfg.raw_dir)
    manifest_path = raw_dir / "manifest.json"
    data_hash = None
    if manifest_path.exists():
        data_hash = json.loads(manifest_path.read_text(encoding="utf-8")).get(
            "close_sha256"
        )

    meta = {
        "data": "Yahoo Finance adjusted close and volume",
        "tickers": list(TICKERS),
        "horizon": cfg.horizon,
        "dev_end": dev_end,
        "holdout_start": holdout_idx,
        "holdout_start_date": str(pd.Timestamp(dates[holdout_idx]).date()),
        "first_date": str(pd.Timestamp(dates[0]).date()),
        "last_date": str(pd.Timestamp(dates[-1]).date()),
        "n_days": int(len(dates)),
        "dates": [str(pd.Timestamp(d).date()) for d in dates],
        "data_sha256": data_hash,
        "survivor_selected": True,
        "feature_names": list(FEATURE_NAMES),
        "fast_features": [FEATURE_NAMES.index(n) for n in FAST_FEATURES],
        "slow_features": [FEATURE_NAMES.index(n) for n in SLOW_FEATURES],
        "all_features": list(range(len(FEATURE_NAMES))),
    }
    return Panel(
        X=X,
        y=y,
        feature_names=FEATURE_NAMES,
        asset_names=TICKERS,
        meta=meta,
    )


def block_shuffle_labels(
    panel: Panel,
    block_len: int,
    seed: int,
) -> Panel:
    """Circular block permutation of the label panel.

    Features and dates are unchanged; the feature-label relationship is
    destroyed while the h-day overlap structure inside blocks is preserved.
    """
    rng = np.random.default_rng(seed)
    T = panel.T
    n_blocks = int(np.ceil(T / block_len))
    order = rng.permutation(n_blocks)
    blocks = [
        np.arange(i * block_len, min((i + 1) * block_len, T)) for i in range(n_blocks)
    ]
    source = np.concatenate([blocks[i] for i in order])[:T]
    y_null = panel.y[source].copy()
    meta = dict(panel.meta)
    meta["null_shuffle"] = {
        "block_len": int(block_len),
        "seed": int(seed),
    }
    return Panel(
        X=panel.X.copy(),
        y=y_null,
        feature_names=panel.feature_names,
        asset_names=panel.asset_names,
        meta=meta,
    )


def make_real_config(horizon: int) -> RealDataConfig:
    return RealDataConfig(horizon=horizon)
