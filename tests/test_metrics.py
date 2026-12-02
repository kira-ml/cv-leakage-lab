import numpy as np

from cvlab.metrics import (
    bottom_quartile_mask,
    daily_cross_sectional_ic,
    kendall_rank_tau,
    mean_ic,
    rank_desc,
)


def test_ic_perfect_and_reversed():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(50, 20))
    ic, _ = mean_ic(y.copy(), y.copy())
    assert np.isclose(ic, 1.0)
    ic_rev, _ = mean_ic(-y, y)
    assert np.isclose(ic_rev, -1.0)


def test_ic_constant_cross_section_is_nan():
    y = np.ones((5, 10))
    ics = daily_cross_sectional_ic(y, y)
    assert np.isnan(ics).all()


def test_ic_min_assets():
    y = np.random.default_rng(1).normal(size=(3, 10))
    ics = daily_cross_sectional_ic(y, y, min_assets=11)
    assert np.isnan(ics).all()


def test_rank_desc():
    np.testing.assert_array_equal(rank_desc(np.array([0.1, 0.3, 0.2])), [3, 1, 2])


def test_bottom_quartile_of_eight():
    ranks = np.arange(1, 9)
    mask = np.array([bottom_quartile_mask(int(r), 8) for r in ranks])
    np.testing.assert_array_equal(
        mask, [False, False, False, False, False, False, True, True]
    )


def test_kendall_identical_and_reversed():
    a = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.isclose(kendall_rank_tau(a, a), 1.0)
    assert np.isclose(kendall_rank_tau(a, -a), -1.0)
