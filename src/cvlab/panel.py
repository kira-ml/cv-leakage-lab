"""Panel container.

The unit of observation is an (asset, day) row.  A panel is ``(T, N, K)``:
``T`` days, ``N`` assets, ``K`` characteristics.  Protocols operate on
integer row indices, which keeps row-wise and day-wise splitters in one API.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Panel:
    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...] = ()
    asset_names: tuple[str, ...] = ()
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.float64)
        if self.X.ndim != 3:
            raise ValueError(f"X must be (T, N, K); got {self.X.shape}")
        T, N, K = self.X.shape
        if self.y.shape != (T, N):
            raise ValueError(f"y must be {(T, N)}; got {self.y.shape}")
        if not np.isfinite(self.X).all():
            raise ValueError("X contains non-finite values")
        if self.feature_names and len(self.feature_names) != K:
            raise ValueError("feature_names length does not match K")
        if self.asset_names and len(self.asset_names) != N:
            raise ValueError("asset_names length does not match N")

        self._T, self._N, self._K = T, N, K
        self._day = np.repeat(np.arange(T), N)
        self._asset = np.tile(np.arange(N), T)
        self._flat_X = self.X.reshape(T * N, K)
        self._flat_y = self.y.reshape(T * N)

        with np.errstate(invalid="ignore"):
            counts = np.sum(np.isfinite(self.y), axis=1, keepdims=True)
            sums = np.nansum(self.y, axis=1, keepdims=True)
            means = np.divide(
                sums,
                counts,
                out=np.full_like(sums, np.nan),
                where=counts > 0,
            )
        self.y_demeaned = self.y - means
        self._flat_y_demeaned = self.y_demeaned.reshape(T * N)

    @property
    def T(self) -> int:
        return self._T

    @property
    def N(self) -> int:
        return self._N

    @property
    def K(self) -> int:
        return self._K

    @property
    def day(self) -> np.ndarray:
        """Day index for every flattened row."""
        return self._day

    @property
    def asset(self) -> np.ndarray:
        """Asset index for every flattened row."""
        return self._asset

    @property
    def flat_X(self) -> np.ndarray:
        return self._flat_X

    @property
    def flat_y(self) -> np.ndarray:
        return self._flat_y

    @property
    def flat_y_demeaned(self) -> np.ndarray:
        return self._flat_y_demeaned

    def rows_for_days(self, days: np.ndarray | int) -> np.ndarray:
        days = np.atleast_1d(np.asarray(days, dtype=int))
        if days.size == 0:
            return np.empty(0, dtype=int)
        if days.min() < 0 or days.max() >= self._T:
            raise IndexError("day index out of range")
        rows = (days[:, None] * self._N + np.arange(self._N)[None, :]).ravel()
        return np.sort(rows)

    def days_for_rows(self, rows: np.ndarray) -> np.ndarray:
        return np.unique(self._day[np.asarray(rows, dtype=int)])

    def slice(self, start: int, end: int) -> "Panel":
        """Day slice that preserves feature/asset metadata."""
        if not 0 <= start < end <= self._T:
            raise IndexError("invalid day slice")
        meta = dict(self.meta)
        meta["source_slice"] = (int(start), int(end))
        return Panel(
            X=self.X[start:end],
            y=self.y[start:end],
            feature_names=self.feature_names,
            asset_names=self.asset_names,
            meta=meta,
        )

    def eval_slice(self, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (predictions-view helper indices, labels) for full days."""
        days = np.asarray(days, dtype=int)
        return days, self.y[days]
