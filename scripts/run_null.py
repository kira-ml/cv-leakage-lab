"""Zero-signal null calibration for the four headline protocols."""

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
from cvlab.runner import HEADLINE_PROTOCOLS, run_seed, save_json  # noqa: E402

REGIMES = {
    "h20_high": {"horizon": 20, "nuisance_persistence": 0.99},
    "h5_high": {"horizon": 5, "nuisance_persistence": 0.99},
}


def _one(task):
    regime, params, seed, out = task
    path = Path(out) / regime / f"seed_{seed}.json"
    if path.exists():
        return str(path)
    cfg = DGPConfig(seed=seed, **params)
    result = run_seed(
        cfg,
        protocols=HEADLINE_PROTOCOLS,
        signal_scale_override=0.0,
    )
    save_json(path, result)
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="h20_high", choices=list(REGIMES))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic" / "null"))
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
