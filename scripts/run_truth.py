"""Run independent draws for the population truth ranking.

These paths are disjoint from the paths used to select models.  The truth is
the mean holdout IC of each candidate after a common final fit on the
development window; it is not the same-path holdout of the selection run.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.generator import DGPConfig  # noqa: E402
from cvlab.runner import run_truth_seed, save_json  # noqa: E402

REGIMES = {
    "h5_low": {"horizon": 5, "nuisance_persistence": 0.20},
    "h5_high": {"horizon": 5, "nuisance_persistence": 0.99},
    "h20_low": {"horizon": 20, "nuisance_persistence": 0.20},
    "h20_high": {"horizon": 20, "nuisance_persistence": 0.99},
}


def _one(task: tuple[str, dict, int, str]) -> str:
    regime_key, params, seed, out_dir = task
    path = Path(out_dir) / regime_key / f"seed_{seed}.json"
    if path.exists():
        return str(path)
    result = run_truth_seed(DGPConfig(seed=seed, **params))
    save_json(path, result)
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--start", type=int, default=9000)
    ap.add_argument("--regime", default="all", choices=["all", *REGIMES])
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic" / "truth"))
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()

    regimes = REGIMES if args.regime == "all" else {args.regime: REGIMES[args.regime]}
    tasks = [
        (key, params, seed, args.out)
        for key, params in regimes.items()
        for seed in range(args.start, args.start + args.seeds)
    ]
    if args.n_jobs <= 1:
        for i, task in enumerate(tasks, 1):
            path = _one(task)
            print(f"[{i}/{len(tasks)}] {path}", flush=True)
    else:
        from joblib import Parallel, delayed

        Path(args.out).mkdir(parents=True, exist_ok=True)
        Parallel(n_jobs=args.n_jobs, verbose=10)(delayed(_one)(task) for task in tasks)


if __name__ == "__main__":
    main()
