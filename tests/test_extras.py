import numpy as np
import pandas as pd

from cvlab.extras import apply_full_scaler, screen_features
from cvlab.generator import DGPConfig, simulate
from cvlab.models import standard_zoo


def _panel():
    cfg = DGPConfig(seed=3, horizon=5, n_days=400, n_assets=12)
    return simulate(cfg)


def test_full_scaler_preserves_shape_and_target():
    panel = _panel()
    scaled = apply_full_scaler(panel)
    assert scaled.X.shape == panel.X.shape
    np.testing.assert_allclose(scaled.y, panel.y, equal_nan=True)
    # A global scaler on already cross-sectionally standardized features is
    # nearly an identity map.  Verify the global moments it enforces.
    flat = scaled.X.reshape(-1, scaled.K)
    np.testing.assert_allclose(flat.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(flat.std(axis=0), 1.0, atol=1e-10)


def test_screen_features_selects_requested_count():
    panel = _panel()
    models = standard_zoo((0, 1, 2), (5, 6, 7, 8, 9), tuple(range(10)))
    screened, chosen = screen_features(panel, models)
    assert len(screened) == len(models)
    for original, spec in zip(models, screened):
        assert len(spec.features) == len(original.features)
        assert spec.name.endswith("__screen_full")
        assert all(0 <= f < panel.K for f in spec.features)
    assert set(chosen) == {m.name for m in models}


def test_real_feature_label_alignment():
    from cvlab.realdata import FEATURE_NAMES, TICKERS, RealDataConfig, build_panel

    rng = np.random.default_rng(0)
    n_days = 800
    dates = pd.bdate_range("2010-01-01", periods=n_days)
    prices = 100 * np.exp(
        np.cumsum(rng.normal(0.0002, 0.01, size=(n_days, len(TICKERS))), axis=0)
    )
    close = pd.DataFrame(prices, index=dates, columns=TICKERS)
    volume = pd.DataFrame(
        rng.lognormal(15, 0.3, size=(n_days, len(TICKERS))),
        index=dates,
        columns=TICKERS,
    )
    cfg = RealDataConfig(
        horizon=5,
        dev_start=str(dates[300].date()),
        holdout_start=str(dates[650].date()),
    )
    panel = build_panel(close, volume, cfg)
    h = cfg.horizon
    # The label at day t is the forward h-day return.
    t = 50
    raw_t = close.index.get_loc(pd.Timestamp(panel.meta["dates"][t]))
    # Reconstruct from the panel dates, not the full history.
    c = close.loc[pd.Timestamp(panel.meta["dates"][t])]
    c_fwd = close.iloc[raw_t + h]
    np.testing.assert_allclose(
        panel.y[t], (c_fwd / c - 1).to_numpy(), rtol=1e-10, atol=1e-12
    )
    # Moment features use only past data.
    mom20 = (c / close.iloc[raw_t - 20] - 1).to_numpy()
    assert np.isfinite(panel.X[t, :, FEATURE_NAMES.index("mom_20")]).all()
    assert np.corrcoef(panel.X[t, :, FEATURE_NAMES.index("mom_20")], mom20)[0, 1] > 0.99
