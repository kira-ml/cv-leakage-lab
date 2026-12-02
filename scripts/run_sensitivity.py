"""Purge/embargo sensitivity on the stress regime."""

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

from cvlab.extras import run_sensitivity_seed  # noqa: E402
from cvlab.generator import DGPConfig  # noqa: E402
from cvlab.runner import save_json  # noqa: E402

REGIMES = {
    "h20_high": {"horizon": 20, "nuisance_persistence": 0.99},
    "h5_high": {"horizon": 5, "nuisance_persistence": 0.99},
}


def grid_for(regime: str) -> list[tuple[int, int]]:
    if regime == "h20_high":
        return [(p, e) for p in (0, 10, 20, 40) for e in (0, 10, 20, 40)]
    # h=5: embargo curve at purge=h, plus purge curve at embargo=0.
    cells = {(5, e) for e in (0, 2, 5, 10)} | {(p, 0) for p in (0, 2, 5, 10)}
    return sorted(cells)


def _one(task):
    regime, params, seed, out = task
    path = Path(out) / regime / f"seed_{seed}.json"
    if path.exists():
        return str(path)
    result = run_sensitivity_seed(DGPConfig(seed=seed, **params), grid_for(regime))
    save_json(path, result)
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="h20_high", choices=list(REGIMES))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument(
        "--out", default=str(ROOT / "results" / "synthetic" / "sensitivity")
    )
    args = ap.parse_args()

    tasks = [
        (args.regime, REGIMES[args.regime], seed, args.out)
        for seed in range(args.start, args.start + args.seeds)
    ]
    if args.n_jobs <= 1:
        for i, task in enumerate(tasks, 1):
            print(f"[{i}/{len(tasks)}] {_one(task)}", flush=True)
    else:
        from joblib import Parallel, delayed

        Parallel(n_jobs=args.n_jobs, verbose=10)(delayed(_one)(task) for task in tasks)


if __name__ == "__main__":
    main()
