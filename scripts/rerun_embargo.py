"""Rerun protocols affected by the additive-embargo correction.

The original embargo removed [b+1, b+e], which is inside the purge window for
e <= h-1.  The corrected embargo removes [b+h, b+h+e).  Naive k-fold and plain
walk-forward are unaffected; purged k-fold, CPCV, and purged walk-forward are
rerun and merged into the existing seed files.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.generator import DGPConfig  # noqa: E402
from cvlab.runner import load_json, run_seed, save_json  # noqa: E402

REGIMES = {
    "h5_low": {"horizon": 5, "nuisance_persistence": 0.20},
    "h5_high": {"horizon": 5, "nuisance_persistence": 0.99},
    "h20_low": {"horizon": 20, "nuisance_persistence": 0.20},
    "h20_high": {"horizon": 20, "nuisance_persistence": 0.99},
}
AFFECTED = ("purged_kfold", "cpcv", "walk_forward_purged")


def _one(task):
    regime, params, seed = task
    path = ROOT / "results" / "synthetic" / "main" / regime / f"seed_{seed}.json"
    old = load_json(path)
    if old.get("embargo_fix_v2"):
        return str(path)
    new = run_seed(DGPConfig(seed=seed, **params), protocols=AFFECTED)
    old["protocols"].update(new["protocols"])
    old["embargo_fix_v2"] = True
    old["embargo_fix_note"] = (
        "embargo additive after the label window; purged/CPCV/wf_purged rerun"
    )
    save_json(path, old)
    return str(path)


def main() -> None:
    tasks = [
        (regime, params, seed)
        for regime, params in REGIMES.items()
        for seed in range(1000, 1030)
    ]
    from joblib import Parallel, delayed

    Parallel(n_jobs=4, verbose=10)(delayed(_one)(task) for task in tasks)


if __name__ == "__main__":
    main()
