"""Integrity and consistency checks for the committed results.

Run after the experiments and summaries.  Exits non-zero if a frozen hash, a
seed count, or a headline summary number does not match the raw files.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cvlab.analysis import compute_truth, is_bottom_quartile  # noqa: E402
from cvlab.metrics import kendalltau  # noqa: E402

FAILS: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(
        ("PASS  " if condition else "FAIL  ")
        + name
        + (f"  [{detail}]" if detail else "")
    )
    if not condition:
        FAILS.append(name)


def load_seeds(path: Path) -> list[dict]:
    files = sorted(path.glob("seed_*.json"))
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def verify_hashes() -> None:
    cfg_path = ROOT / "configs" / "main.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    payload = {
        k: v
        for k, v in cfg.items()
        if k not in ("config_sha256", "experiment_source_sha256", "experiment_modules")
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    check(
        "config sha256",
        hashlib.sha256(canonical).hexdigest() == cfg["config_sha256"],
    )
    try:
        from freeze_config import EXPERIMENT_MODULES, source_hash

        check(
            "frozen source sha256",
            source_hash(EXPERIMENT_MODULES) == cfg["experiment_source_sha256"],
        )
    except Exception as exc:  # pragma: no cover
        check("frozen source sha256", False, str(exc))


def verify_main() -> dict:
    summary_path = ROOT / "results" / "summary" / "main_summary.json"
    if not summary_path.exists():
        check("main summary exists", False)
        return {}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    protocols = summary["protocols"]
    for regime, s in summary["regimes"].items():
        main_rows = load_seeds(ROOT / "results" / "synthetic" / "main" / regime)
        truth_rows = load_seeds(ROOT / "results" / "synthetic" / "truth" / regime)
        check(
            f"{regime}: 30 selection seeds", len(main_rows) == 30, str(len(main_rows))
        )
        check(f"{regime}: 60 truth seeds", len(truth_rows) == 60, str(len(truth_rows)))
        truth = compute_truth(truth_rows)
        truth_ic = np.array([truth["ic"][m] for m in truth["models"]])
        truth_rank = np.array([truth["rank"][m] for m in truth["models"]])
        for p in protocols:
            bqr, taus = [], []
            for row in main_rows:
                scores = np.array(
                    [row["protocols"][p]["scores"][m] for m in truth["models"]]
                )
                idx = int(np.argmax(scores))
                bqr.append(
                    float(
                        is_bottom_quartile(int(truth_rank[idx]), len(truth["models"]))
                    )
                )
                taus.append(float(kendalltau(scores, truth_ic).statistic))
            reported = s["protocols"][p]["bottom_quartile_rate"]["mean"]
            check(
                f"{regime}/{p}: BQR matches raw",
                abs(float(np.mean(bqr)) - reported) < 1e-10,
                f"{np.mean(bqr):.4f} vs {reported:.4f}",
            )
            reported_tau = s["protocols"][p]["kendall_tau"]["mean"]
            check(
                f"{regime}/{p}: tau matches raw",
                abs(float(np.mean(taus)) - reported_tau) < 1e-9,
            )
            reported = s["protocols"][p]
            check(
                f"{regime}/{p}: bottom-half >= BQR",
                reported["bottom_half_rate"]["mean"]
                >= reported["bottom_quartile_rate"]["mean"] - 1e-12,
            )
            check(
                f"{regime}/{p}: truth-bootstrap BQR present",
                reported.get("bottom_quartile_rate_truth") is not None,
            )
    return summary


def verify_diagnostics() -> None:
    sens = ROOT / "results" / "summary" / "sensitivity_h20_high.json"
    if sens.exists():
        s = json.loads(sens.read_text(encoding="utf-8"))
        check(
            "sensitivity h20_high: 16 cells",
            len(s["cells"]) == 16,
            str(len(s["cells"])),
        )
        check(
            "sensitivity h20_high: n=20 per cell",
            all(c["n"] == 20 for c in s["cells"]),
        )
        check("sensitivity decision rule present", s.get("decision_rule") is not None)
    else:
        check("sensitivity h20_high summary exists", False)

    null = ROOT / "results" / "summary" / "null_summary.json"
    if null.exists():
        s = json.loads(null.read_text(encoding="utf-8"))
        for regime, d in s.items():
            check(f"null {regime}: 10 seeds", d["n_seeds"] == 10, str(d["n_seeds"]))
    else:
        check("null summary exists", False)

    inj = ROOT / "results" / "summary" / "injection_summary.json"
    if inj.exists():
        s = json.loads(inj.read_text(encoding="utf-8"))
        for v in ("baseline", "scaler_full", "screen_full"):
            check(f"injection {v}: present", v in s["variants"])
            check(f"injection {v}: 20 seeds", s["variants"][v]["n"] == 20)
        check("injection null screen present", s.get("null_screen") is not None)
    else:
        check("injection summary exists", False)

    cap = ROOT / "results" / "synthetic" / "capacity" / "summary.json"
    check("capacity check present", cap.exists())


def verify_real() -> None:
    root = ROOT / "results" / "real"
    summary = ROOT / "results" / "summary" / "real_summary.json"
    if not summary.exists():
        check("real summary exists", False)
        return
    real = json.loads(summary.read_text(encoding="utf-8"))
    for hname, data in real.items():
        main_path = root / hname / "main.json"
        main = json.loads(main_path.read_text(encoding="utf-8"))
        models = main["model_order"]
        for m in models:
            daily = np.asarray(main["holdout_daily_ic"][m], dtype=float)
            mean = float(np.nanmean(daily))
            check(
                f"{hname}/{m}: holdout mean matches daily IC",
                abs(mean - main["holdout_ic"][m]) < 1e-9,
                f"{mean:.6f} vs {main['holdout_ic'][m]:.6f}",
            )
        check(f"{hname}: four protocols", len(main["protocols"]) >= 4)
        check(f"{hname}: 8 models", len(models) == 8, str(len(models)))


def key_numbers(summary: dict) -> None:
    if not summary:
        return
    print("\n--- key numbers ---")
    for regime in ("h20_high", "h20_low", "h5_high", "h5_low"):
        s = summary["regimes"][regime]
        line = [regime]
        for p in ("naive_kfold", "walk_forward", "purged_kfold", "cpcv"):
            v = s["protocols"][p]["bottom_quartile_rate"]
            line.append(f"{p}={v['mean']:.2f}[{v['ci_lo']:.2f},{v['ci_hi']:.2f}]")
        print("  " + " ".join(line))
        print(
            "    bias: "
            + " ".join(
                f"{p}={s['protocols'][p]['selected_bias']['mean']:+.4f}"
                for p in ("naive_kfold", "purged_kfold", "cpcv")
            )
        )
    print("  truth rank 1:", summary["regimes"]["h20_high"]["truth"]["rank"])


def main() -> None:
    verify_hashes()
    summary = verify_main()
    verify_diagnostics()
    verify_real()
    key_numbers(summary)
    print(f"\n{len(FAILS)} failures")
    if FAILS:
        sys.exit(1)


if __name__ == "__main__":
    main()
