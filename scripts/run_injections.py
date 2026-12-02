"""Injected leakage variants: full-sample scaling, full-sample feature screening."""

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

from cvlab.extras import run_injection_seed  # noqa: E402
from cvlab.generator import DGPConfig  # noqa: E402
from cvlab.runner import save_json  # noqa: E402


def _one(task):
    seed, signal_scale, out = task
    path = Path(out) / f"seed_{seed}.json"
    if path.exists():
        return str(path)
    result = run_injection_seed(
        DGPConfig(seed=seed, horizon=20, nuisance_persistence=0.99),
        signal_scale=signal_scale,
    )
    save_json(path, result)
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--null", action="store_true", help="zero-signal screen test")
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic" / "injections"))
    args = ap.parse_args()

    sub = "null" if args.null else "h20_high"
    out = Path(args.out) / sub
    tasks = [
        (seed, 0.0 if args.null else None, out)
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
