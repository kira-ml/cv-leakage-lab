import numpy as np

from cvlab.generator import DGPConfig, simulate


def test_generator_is_reproducible():
    cfg = DGPConfig(seed=42, horizon=5, n_days=400, n_assets=20)
    a = simulate(cfg)
    b = simulate(cfg)
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_allclose(a.y, b.y, equal_nan=True)


def test_labels_are_exact_forward_sums():
    cfg = DGPConfig(seed=7, horizon=5, n_days=300, n_assets=12)
    panel = simulate(cfg)
    r = panel.meta["returns"]
    h = cfg.horizon
    for t in (0, 1, 17, 50):
        expected = r[t + 1 : t + h + 1].sum(axis=0)
        np.testing.assert_allclose(panel.y[t], expected, rtol=1e-12, atol=1e-12)


def test_labels_tail_is_nan():
    cfg = DGPConfig(seed=8, horizon=10, n_days=300, n_assets=8)
    panel = simulate(cfg)
    assert np.isnan(panel.y[-10:]).all()
    assert np.isfinite(panel.y[-11]).all()


def test_dev_and_holdout_do_not_share_label_returns():
    cfg = DGPConfig(seed=9, horizon=10, n_days=500, n_assets=8)
    panel = simulate(cfg)
    dev_end = panel.meta["dev_end"]
    holdout_start = panel.meta["holdout_start"]
    # Last development label ends at dev_end - 1 + h, before the holdout starts.
    assert dev_end - 1 + cfg.horizon < holdout_start


def test_cross_sectional_features_are_standardized():
    cfg = DGPConfig(seed=11, horizon=5, n_days=200, n_assets=15)
    panel = simulate(cfg)
    means = panel.X.mean(axis=1)
    stds = panel.X.std(axis=1)
    assert np.allclose(means, 0.0, atol=1e-10)
    assert np.allclose(stds, 1.0, atol=1e-10)


def test_demeaned_target_has_zero_cross_sectional_mean():
    cfg = DGPConfig(seed=12, horizon=5, n_days=200, n_assets=10)
    panel = simulate(cfg)
    valid = np.isfinite(panel.y_demeaned)
    means = np.nansum(panel.y_demeaned, axis=1)
    assert np.allclose(means[valid.all(axis=1)], 0.0, atol=1e-12)


def test_zero_signal_has_no_oracle_ic():
    cfg = DGPConfig(
        seed=13,
        horizon=10,
        n_days=400,
        n_assets=20,
        signal_scale=0.0,
    )
    panel = simulate(cfg)
    assert abs(panel.meta["oracle_linear_ic_dev"]) < 0.02
