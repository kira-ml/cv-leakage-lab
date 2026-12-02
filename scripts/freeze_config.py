"""Freeze the confirmatory config and record experiment source hashes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.generator import DGPConfig  # noqa: E402
from cvlab.models import standard_zoo  # noqa: E402

EXPERIMENT_MODULES = [
    "src/cvlab/__init__.py",
    "src/cvlab/generator.py",
    "src/cvlab/models.py",
    "src/cvlab/panel.py",
    "src/cvlab/protocols.py",
    "src/cvlab/metrics.py",
    "src/cvlab/runner.py",
    "src/cvlab/analysis.py",
    "src/cvlab/extras.py",
    "src/cvlab/realdata.py",
    "src/cvlab/intervals.py",
    "src/cvlab/plotting.py",
]

REGIMES = {
    "h5_low": {"horizon": 5, "nuisance_persistence": 0.20},
    "h5_high": {"horizon": 5, "nuisance_persistence": 0.99},
    "h20_low": {"horizon": 20, "nuisance_persistence": 0.20},
    "h20_high": {"horizon": 20, "nuisance_persistence": 0.99},
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_hash(paths: list[str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(paths):
        path = ROOT / rel
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        # Normalize line endings so the hash is identical in a Windows worktree
        # and a fresh LF checkout.  The committed blobs are LF.
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\0")
    return h.hexdigest()


def main() -> None:
    dgp = asdict(DGPConfig())
    zoo = standard_zoo((0, 1, 2), (5, 6, 7, 8, 9), tuple(range(10)))
    payload = {
        "project": "cv-leakage-lab",
        "frozen_at": "2026-12-01",
        "preregistration": "docs/00_preregistration.md",
        "dgp": dgp,
        "regimes": REGIMES,
        "protocols": {
            "naive_kfold": {"n_splits": 5, "purge": 0, "embargo": 0},
            "walk_forward": {
                "n_splits": 5,
                "initial_train_frac": 0.4,
                "purge": 0,
                "embargo": 0,
            },
            "purged_kfold": {"n_splits": 5, "purge": "h", "embargo": "h"},
            "cpcv": {
                "n_groups": 6,
                "n_test_groups": 2,
                "purge": "h",
                "embargo": "h",
            },
            "naive_day_kfold": {"n_splits": 5, "purge": 0, "embargo": 0},
            "walk_forward_purged": {
                "n_splits": 5,
                "initial_train_frac": 0.4,
                "purge": "h",
                "embargo": "h",
            },
        },
        "models": [
            {
                "name": m.name,
                "features": list(m.features),
                "kind": m.kind,
                "params": m.params,
            }
            for m in zoo
        ],
        "seeds": {
            "selection": {"start": 1000, "count": 30},
            "truth": {"start": 9000, "count": 60},
            "sensitivity": {"start": 1000, "count": 20},
            "null": {"start": 2000, "count": 10},
            "injections": {"start": 1000, "count": 20},
            "pilot": {"start": 100, "count": 2},
        },
        "primary_contrast": "h20_high: BQR(naive_kfold) - BQR(purged_kfold)",
        "primary_estimand": "bottom_quartile_rate",
        "decision_rule": {
            "cell": "purge=h, embargo=h",
            "within_pp_of_grid_min": 5,
            "relative_reduction_vs_00": 0.5,
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    config_sha = sha256_bytes(canonical)
    src_sha = source_hash(EXPERIMENT_MODULES)
    payload["config_sha256"] = config_sha
    payload["experiment_source_sha256"] = src_sha
    payload["experiment_modules"] = EXPERIMENT_MODULES

    out = ROOT / "configs" / "main.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"config_sha256": config_sha, "source_sha256": src_sha}, indent=2))


if __name__ == "__main__":
    main()
