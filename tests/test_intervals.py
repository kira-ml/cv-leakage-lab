import numpy as np

from cvlab.intervals import rate_with_wilson, wilson_interval


def test_wilson_boundaries():
    lo, hi = wilson_interval(30, 30)
    assert 0.85 < lo < 0.90
    assert np.isclose(hi, 1.0)
    lo, hi = wilson_interval(0, 30)
    assert np.isclose(lo, 0.0)
    assert 0.10 < hi < 0.13


def test_wilson_midpoint_narrows_with_n():
    lo1, hi1 = wilson_interval(15, 30)
    lo2, hi2 = wilson_interval(150, 300)
    assert (hi1 - lo1) > (hi2 - lo2)


def test_rate_with_wilson_counts():
    out = rate_with_wilson([True, True, False, False])
    assert out["k"] == 2 and out["n"] == 4
    assert np.isclose(out["mean"], 0.5)
    assert out["wilson_lo"] < 0.5 < out["wilson_hi"]
