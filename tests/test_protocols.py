import numpy as np
import pytest

from cvlab.panel import Panel
from cvlab.protocols import (
    cpcv,
    embargo_days,
    naive_day_kfold,
    naive_kfold,
    purge_days,
    purged_kfold,
    walk_forward,
)


def _panel(T: int = 120, N: int = 6, K: int = 3) -> Panel:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(T, N, K))
    y = rng.normal(size=(T, N))
    y[-5:] = np.nan
    return Panel(X=X, y=y)


def _windows(days, h):
    return {(int(t) + 1, int(t) + h) for t in days}


def test_purge_contiguous_exact():
    train = np.arange(0, 1000)
    test = np.arange(500, 600)
    kept = purge_days(train, test, horizon=20)
    removed = np.setdiff1d(train, kept)
    expected = np.arange(500 + 1 - 20, 599 + 20)
    np.testing.assert_array_equal(removed, expected)


def test_purge_scattered_keeps_gap():
    train = np.arange(0, 500)
    test = np.array([200, 400])
    kept = purge_days(train, test, horizon=10)
    # A day in the middle of the gap overlaps neither test window.
    assert 300 in kept
    # Neighbours of test days are removed; the day just outside the window is kept.
    assert 191 not in kept and 209 not in kept
    assert 190 in kept and 210 in kept
    assert 391 not in kept and 409 not in kept
    assert 390 in kept and 410 in kept


def test_embargo_exact():
    train = np.arange(0, 1000)
    test = np.arange(500, 600)
    kept = embargo_days(train, test, embargo=7)
    removed = np.setdiff1d(train, kept)
    np.testing.assert_array_equal(removed, np.arange(600, 607))


def test_embargo_is_additive_to_purge():
    train = np.arange(0, 700)
    test = np.arange(500, 600)
    purged = purge_days(train, test, horizon=20)
    kept = embargo_days(purged, test, embargo=10, horizon=20)
    removed = np.setdiff1d(purged, kept)
    # Purge ends at 618; the first ten embargo days are 619..628.
    np.testing.assert_array_equal(removed, np.arange(619, 629))


def test_protocols_have_disjoint_train_test():
    panel = _panel()
    for folds in (
        naive_kfold(panel, 5, seed=1),
        naive_day_kfold(panel, 5, seed=1),
        walk_forward(panel, 5, 0.4),
        purged_kfold(panel, 5, horizon=5, embargo=5),
        cpcv(panel, 4, 2, horizon=5, embargo=5),
    ):
        for fold in folds:
            assert np.intersect1d(fold.train_rows, fold.test_rows).size == 0


def test_purged_kfold_has_no_label_overlap():
    panel = _panel(T=200, N=4)
    h = 7
    for fold in purged_kfold(panel, 5, horizon=h, embargo=3):
        train_windows = _windows(fold.train_days, h)
        test_windows = _windows(fold.test_days, h)
        for a, b in train_windows:
            for c, d in test_windows:
                assert b < c or d < a, (a, b, c, d)


def test_cpcv_combinatorics():
    panel = _panel(T=120, N=3)
    folds = cpcv(panel, n_groups=6, n_test_groups=2, horizon=3, embargo=3)
    assert len(folds) == 15
    counts = np.zeros(panel.T, dtype=int)
    for fold in folds:
        counts[fold.test_days] += 1
    np.testing.assert_array_equal(counts, np.full(panel.T, 5))


def test_walk_forward_is_forward_only():
    panel = _panel(T=100, N=3)
    folds = walk_forward(panel, 5, 0.4)
    for fold in folds:
        assert fold.train_days.max() < fold.test_days.min()
    assert folds[-1].test_days.max() == panel.T - 1


def test_purge_does_not_delete_all_training_data():
    panel = _panel(T=150, N=4)
    folds = purged_kfold(panel, 5, horizon=10, embargo=10)
    assert all(f.train_rows.size > 0 for f in folds)


def test_bad_protocol_name():
    panel = _panel()
    from cvlab.protocols import make_protocol

    with pytest.raises(KeyError):
        make_protocol("not_a_protocol", panel)
