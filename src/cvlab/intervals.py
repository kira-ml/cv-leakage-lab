"""Interval helpers for proportions.

The pre-registered analysis used a percentile bootstrap over paths.  At a
boundary (0/30 or 30/30) that interval is degenerate.  The report therefore
adds Wilson score intervals for binary rates; the point estimates and the
pre-registered bootstrap remain in the summary.
"""

from __future__ import annotations

import math


def wilson_interval(
    k: int, n: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    if k == 0:
        lo = 0.0
    if k == n:
        hi = 1.0
    return (lo, hi)


def rate_with_wilson(flags) -> dict:
    flags = list(flags)
    n = len(flags)
    k = int(sum(bool(x) for x in flags))
    lo, hi = wilson_interval(k, n)
    return {
        "k": k,
        "n": n,
        "mean": k / n if n else float("nan"),
        "wilson_lo": lo,
        "wilson_hi": hi,
    }
