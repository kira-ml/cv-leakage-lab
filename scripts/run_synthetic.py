"""Run the synthetic protocol benchmark.

Usage
-----
python scripts/run_synthetic.py --seeds 30 --start 1000 --n-jobs 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.generator import DGPConfig  # noqa: E402
from cvlab.runner import run_seed, save_json  # noqa: E402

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
    cfg = DGPConfig(seed=seed, **params)
    result = run_seed(cfg)
    result["embargo_fix_v2"] = True
    result["embargo_fix_note"] = (
        "embargo additive after the label window; purged/CPCV/wf_purged rerun"
    )
    save_json(path, result)
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--regime", default="all", choices=["all", *REGIMES])
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic" / "main"))
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    regimes = REGIMES if args.regime == "all" else {args.regime: REGIMES[args.regime]}
    tasks = [
        (key, params, seed, args.out)
        for key, params in regimes.items()
        for seed in range(args.start, args.start + args.seeds)
    ]
    if args.dry_run:
        print(f"{len(tasks)} tasks")
        for t in tasks[:5]:
            print(t)
        return

    if args.n_jobs <= 1:
        for i, task in enumerate(tasks, 1):
            path = _one(task)
            print(f"[{i}/{len(tasks)}] {path}", flush=True)
    else:
        # Imported lazily so a sequential run has no joblib dependency.
        from joblib import Parallel, delayed

        Path(args.out).mkdir(parents=True, exist_ok=True)
        paths = Parallel(n_jobs=args.n_jobs, verbose=10)(
            delayed(_one)(task) for task in tasks
        )
        print(f"finished {len(paths)} seeds")


if __name__ == "__main__":
    if os.name == "nt":
        # joblib/loky needs an explicit entry point on Windows; this guard is it.
        pass
    main()
