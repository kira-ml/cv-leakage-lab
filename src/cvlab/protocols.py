"""Validation protocols.

All splitters return a list of :class:`Fold` objects with integer row indices
into the flattened ``(T * N)`` panel.  Day-level protocols expand complete
cross-sections; the row-wise naive splitter does not.

Purge definition
----------------
A label at day ``t`` is the sum of returns on days ``t+1 .. t+h``.  A training
label is purged when its return window intersects the return window of *any*
test label.  For a contiguous test run ``[a, b]`` this removes training days
``[a + 1 - h, b + h - 1]``.  The implementation uses the run union rather than
a fixed-width heuristic so scattered test folds are handled exactly.

Embargo definition
------------------
An embargo of ``e`` days removes the next ``e`` training days after the test
label window, ``[b + h, b + h + e)`` for a contiguous test run ``[a, b]``.  It
is additive to purging and is intended for serial dependence that survives
label-window purging.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .panel import Panel


@dataclass(frozen=True)
class Fold:
    train_rows: np.ndarray
    test_rows: np.ndarray
    train_days: np.ndarray
    test_days: np.ndarray
    split_id: int
    groups: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.train_rows.size == 0:
            raise ValueError(f"fold {self.split_id}: empty training set")
        if self.test_rows.size == 0:
            raise ValueError(f"fold {self.split_id}: empty test set")
        if np.intersect1d(self.train_rows, self.test_rows).size:
            raise ValueError(f"fold {self.split_id}: train/test rows overlap")


def _runs(sorted_days: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous inclusive runs in a sorted unique day array."""
    if sorted_days.size == 0:
        return []
    breaks = np.where(np.diff(sorted_days) > 1)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, sorted_days.size - 1]
    return [(int(sorted_days[s]), int(sorted_days[e])) for s, e in zip(starts, ends)]


def purge_days(
    train_days: np.ndarray, test_days: np.ndarray, horizon: int
) -> np.ndarray:
    """Remove training days whose label window overlaps any test label window."""
    train = np.sort(np.unique(np.asarray(train_days, dtype=int)))
    test = np.sort(np.unique(np.asarray(test_days, dtype=int)))
    if horizon <= 0 or train.size == 0 or test.size == 0:
        return train
    remove = np.zeros(train.size, dtype=bool)
    for a, b in _runs(test):
        lo = a + 1 - horizon
        hi = b + horizon - 1
        remove |= (train >= lo) & (train <= hi)
    return train[~remove]


def embargo_days(
    train_days: np.ndarray, test_days: np.ndarray, embargo: int, horizon: int = 0
) -> np.ndarray:
    """Remove ``embargo`` training days after the test label window.

    The purge removes every training label that overlaps a test label.  The
    embargo is additive to that: for a contiguous test run ``[a, b]`` whose
    labels end at ``b + horizon``, it removes the next ``embargo`` training
    days ``[b + horizon, b + horizon + embargo)``.  With ``horizon = 0`` this
    starts one day after the test day.
    """
    train = np.sort(np.unique(np.asarray(train_days, dtype=int)))
    test = np.sort(np.unique(np.asarray(test_days, dtype=int)))
    if embargo <= 0 or train.size == 0 or test.size == 0:
        return train
    remove = np.zeros(train.size, dtype=bool)
    for _, b in _runs(test):
        start = b + (horizon if horizon > 0 else 1)
        remove |= (train >= start) & (train < start + embargo)
    return train[~remove]


def _fold_from_days(
    panel: Panel,
    train_days: np.ndarray,
    test_days: np.ndarray,
    split_id: int,
    groups: tuple[int, ...] | None = None,
) -> Fold:
    train_days = np.sort(np.unique(np.asarray(train_days, dtype=int)))
    test_days = np.sort(np.unique(np.asarray(test_days, dtype=int)))
    return Fold(
        train_rows=panel.rows_for_days(train_days),
        test_rows=panel.rows_for_days(test_days),
        train_days=train_days,
        test_days=test_days,
        split_id=split_id,
        groups=groups,
    )


def naive_kfold(panel: Panel, n_splits: int = 5, seed: int = 0) -> list[Fold]:
    """Shuffle (asset, day) rows into folds.  The canonical leaky baseline."""
    from sklearn.model_selection import KFold

    rows = np.arange(panel.T * panel.N)
    folds: list[Fold] = []
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for i, (train_rows, test_rows) in enumerate(kf.split(rows)):
        folds.append(
            Fold(
                train_rows=np.asarray(train_rows, dtype=int),
                test_rows=np.asarray(test_rows, dtype=int),
                train_days=panel.days_for_rows(train_rows),
                test_days=panel.days_for_rows(test_rows),
                split_id=i,
            )
        )
    return folds


def naive_day_kfold(panel: Panel, n_splits: int = 5, seed: int = 0) -> list[Fold]:
    """Shuffle whole days into folds, with no purge or embargo.

    This is the mechanism ablation: it removes cross-sectional row leakage but
    keeps the temporal boundary leak.
    """
    from sklearn.model_selection import KFold

    days = np.arange(panel.T)
    folds: list[Fold] = []
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for i, (train_days, test_days) in enumerate(kf.split(days)):
        folds.append(_fold_from_days(panel, train_days, test_days, i))
    return folds


def walk_forward(
    panel: Panel,
    n_splits: int = 5,
    initial_train_frac: float = 0.4,
    horizon: int = 0,
    embargo: int = 0,
) -> list[Fold]:
    """Expanding-window walk-forward with contiguous test blocks.

    ``horizon=0, embargo=0`` is the common practitioner implementation.  Set
    ``horizon=h`` for the purged walk-forward diagnostic.
    """
    if not 0.0 < initial_train_frac < 1.0:
        raise ValueError("initial_train_frac must be in (0, 1)")
    T = panel.T
    start = int(round(initial_train_frac * T))
    if start < horizon + 10:
        raise ValueError("initial training window too short")
    edges = np.linspace(start, T, n_splits + 1)
    edges = np.round(edges).astype(int)
    if np.any(np.diff(edges) <= 0):
        raise ValueError("empty walk-forward test block")
    folds: list[Fold] = []
    all_days = np.arange(T)
    for i in range(n_splits):
        test_days = all_days[edges[i] : edges[i + 1]]
        train_days = all_days[: edges[i]]
        train_days = purge_days(train_days, test_days, horizon)
        train_days = embargo_days(train_days, test_days, embargo, horizon=horizon)
        folds.append(_fold_from_days(panel, train_days, test_days, i))
    return folds


def purged_kfold(
    panel: Panel,
    n_splits: int = 5,
    horizon: int = 20,
    embargo: int = 20,
) -> list[Fold]:
    """Contiguous blocked k-fold with purge and embargo.

    Contiguous test blocks are used deliberately.  Scattering test days across
    a long label horizon purges almost the entire training set; comparing that
    to walk-forward would confound leakage with data starvation.
    """
    T = panel.T
    blocks = np.array_split(np.arange(T), n_splits)
    folds: list[Fold] = []
    all_days = np.arange(T)
    for i, test_days in enumerate(blocks):
        train_days = np.setdiff1d(all_days, test_days, assume_unique=True)
        train_days = purge_days(train_days, test_days, horizon)
        train_days = embargo_days(train_days, test_days, embargo, horizon=horizon)
        folds.append(_fold_from_days(panel, train_days, test_days, i))
    return folds


def cpcv(
    panel: Panel,
    n_groups: int = 6,
    n_test_groups: int = 2,
    horizon: int = 20,
    embargo: int = 20,
) -> list[Fold]:
    """Combinatorial purged cross-validation (Lopez de Prado, 2018).

    Contiguous groups; every combination of ``n_test_groups`` groups is a
    split.  With ``n_groups=6`` and ``n_test_groups=2`` there are 15 splits and
    each day is tested ``C(5, 1) = 5`` times.
    """
    if not 1 <= n_test_groups < n_groups:
        raise ValueError("need 1 <= n_test_groups < n_groups")
    T = panel.T
    groups = np.array_split(np.arange(T), n_groups)
    all_days = np.arange(T)
    folds: list[Fold] = []
    for split_id, combo in enumerate(combinations(range(n_groups), n_test_groups)):
        test_days = np.concatenate([groups[g] for g in combo])
        train_days = np.setdiff1d(all_days, test_days, assume_unique=True)
        train_days = purge_days(train_days, test_days, horizon)
        train_days = embargo_days(train_days, test_days, embargo, horizon=horizon)
        folds.append(
            _fold_from_days(panel, train_days, test_days, split_id, tuple(combo))
        )
    return folds


PROTOCOLS = {
    "naive_kfold": naive_kfold,
    "naive_day_kfold": naive_day_kfold,
    "walk_forward": walk_forward,
    "purged_kfold": purged_kfold,
    "cpcv": cpcv,
}


def make_protocol(
    name: str,
    panel: Panel,
    *,
    seed: int = 0,
    horizon: int = 20,
    embargo: int = 20,
    n_splits: int = 5,
    initial_train_frac: float = 0.4,
    n_groups: int = 6,
    n_test_groups: int = 2,
) -> list[Fold]:
    """Dispatch a named protocol with a single explicit parameter set."""
    if name == "naive_kfold":
        return naive_kfold(panel, n_splits=n_splits, seed=seed)
    if name == "naive_day_kfold":
        return naive_day_kfold(panel, n_splits=n_splits, seed=seed)
    if name == "walk_forward":
        return walk_forward(
            panel,
            n_splits=n_splits,
            initial_train_frac=initial_train_frac,
            horizon=0,
            embargo=0,
        )
    if name == "walk_forward_purged":
        return walk_forward(
            panel,
            n_splits=n_splits,
            initial_train_frac=initial_train_frac,
            horizon=horizon,
            embargo=embargo,
        )
    if name == "purged_kfold":
        return purged_kfold(panel, n_splits=n_splits, horizon=horizon, embargo=embargo)
    if name == "cpcv":
        return cpcv(
            panel,
            n_groups=n_groups,
            n_test_groups=n_test_groups,
            horizon=horizon,
            embargo=embargo,
        )
    raise KeyError(f"unknown protocol: {name}")


def fold_summary(folds: list[Fold], panel: Panel) -> dict:
    """Diagnostics used in the results tables."""
    train_frac = np.array([f.train_rows.size / (panel.T * panel.N) for f in folds])
    test_frac = np.array([f.test_rows.size / (panel.T * panel.N) for f in folds])
    return {
        "n_splits": len(folds),
        "mean_train_frac": float(train_frac.mean()),
        "min_train_frac": float(train_frac.min()),
        "mean_test_frac": float(test_frac.mean()),
        "test_days_per_split": [int(f.test_days.size) for f in folds],
    }
