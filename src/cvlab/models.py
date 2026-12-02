"""Candidate model zoo.

Hyperparameters are fixed before the confirmatory run.  No protocol is allowed
to tune them on its own test folds; that would confound split design with a
second, deliberate leak.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


@dataclass(frozen=True)
class ModelSpec:
    name: str
    features: tuple[int, ...]
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def make_estimator(self, seed: int):
        if self.kind == "ridge":
            return Ridge(**self.params)
        if self.kind == "gbm":
            params = dict(self.params)
            params.setdefault("random_state", seed)
            params.setdefault("early_stopping", False)
            return HistGradientBoostingRegressor(**params)
        raise KeyError(f"unknown model kind: {self.kind}")

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        seed: int = 0,
    ) -> np.ndarray:
        est = self.make_estimator(seed)
        est.fit(X_train[:, self.features], y_train)
        return np.asarray(est.predict(X_test[:, self.features]), dtype=float)


def standard_zoo(
    fast_features: tuple[int, ...],
    slow_features: tuple[int, ...],
    all_features: tuple[int, ...],
) -> list[ModelSpec]:
    """Eight pre-registered candidates spanning parsimony and flexibility."""
    gbm_common = {
        "max_bins": 32,
        "learning_rate": 0.08,
        "early_stopping": False,
    }
    return [
        ModelSpec(
            "ridge_fast_a1",
            tuple(fast_features),
            "ridge",
            {"alpha": 1.0},
            "Parsimonious linear model on the fast characteristics.",
        ),
        ModelSpec(
            "ridge_all_a100",
            tuple(all_features),
            "ridge",
            {"alpha": 100.0},
            "Weakly regularized linear model on every characteristic.",
        ),
        ModelSpec(
            "ridge_all_a1e4",
            tuple(all_features),
            "ridge",
            {"alpha": 10_000.0},
            "Moderately regularized linear model on every characteristic.",
        ),
        ModelSpec(
            "ridge_all_a1e6",
            tuple(all_features),
            "ridge",
            {"alpha": 1_000_000.0},
            "Strongly regularized linear model on every characteristic.",
        ),
        ModelSpec(
            "ridge_slow_a1e4",
            tuple(slow_features),
            "ridge",
            {"alpha": 10_000.0},
            "Linear model on slow nuisance characteristics only.",
        ),
        ModelSpec(
            "gbm_shallow_all",
            tuple(all_features),
            "gbm",
            {
                **gbm_common,
                "max_depth": 2,
                "max_iter": 100,
                "min_samples_leaf": 100,
                "l2_regularization": 1.0,
            },
            "Shallow boosted trees on every characteristic.",
        ),
        ModelSpec(
            "gbm_deep_all",
            tuple(all_features),
            "gbm",
            {
                **gbm_common,
                "max_depth": 6,
                "max_iter": 100,
                "min_samples_leaf": 100,
                "l2_regularization": 1.0,
            },
            "Flexible boosted trees on every characteristic.",
        ),
        ModelSpec(
            "gbm_deep_slow",
            tuple(slow_features),
            "gbm",
            {
                **gbm_common,
                "max_depth": 8,
                "max_iter": 100,
                "min_samples_leaf": 20,
                "l2_regularization": 0.1,
            },
            "High-capacity trees on slow nuisance characteristics only.",
        ),
    ]


def real_zoo(feature_names: tuple[str, ...]) -> list[ModelSpec]:
    """Same model families with feature groups defined by name."""
    names = list(feature_names)
    fast_tokens = ("rev_1", "mom_5", "mom_20")
    slow_tokens = ("mom_120", "mom_250", "vol_60", "vol_20", "beta_60")
    fast = tuple(i for i, n in enumerate(names) if n in fast_tokens)
    slow = tuple(i for i, n in enumerate(names) if n in slow_tokens)
    all_features = tuple(range(len(names)))
    if not fast or not slow:
        raise ValueError("real feature names do not match the expected groups")
    return standard_zoo(fast, slow, all_features)


def with_features(spec: ModelSpec, features: tuple[int, ...], suffix: str) -> ModelSpec:
    return ModelSpec(
        name=f"{spec.name}__{suffix}",
        features=tuple(features),
        kind=spec.kind,
        params=dict(spec.params),
        note=spec.note,
    )
