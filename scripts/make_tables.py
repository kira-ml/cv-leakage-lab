"""Build Markdown/CSV tables from the result summaries.

Tables are generated, never hand-typed, so the note and one-pager cannot drift
from the committed results.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab.intervals import rate_with_wilson  # noqa: E402

SUMMARY = ROOT / "results" / "summary"
OUT = SUMMARY / "tables"


def _load(name):
    p = SUMMARY / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _ci(d, nd=3, scale=1.0):
    if d is None:
        return "n/a"
    return (
        f"{d['mean'] * scale:.{nd}f} "
        f"[{d['ci_lo'] * scale:.{nd}f}, {d['ci_hi'] * scale:.{nd}f}]"
    )


def _wilson_from_flags(flags, nd=3):
    out = rate_with_wilson(flags)
    return (
        f"{out['mean']:.{nd}f} [{out['wilson_lo']:.{nd}f}, {out['wilson_hi']:.{nd}f}]"
    )


def _wilson_from_mean(mean: float, n: int, nd=3):
    k = int(round(mean * n))
    out = rate_with_wilson([True] * k + [False] * (n - k))
    return (
        f"{out['mean']:.{nd}f} [{out['wilson_lo']:.{nd}f}, {out['wilson_hi']:.{nd}f}]"
    )


def _write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    (OUT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    main = _load("main_summary.json")
    if main:
        header = [
            "regime",
            "protocol",
            "BQR (Wilson 95%)",
            "bottom-half rate (Wilson 95%)",
            "worst-model rate (Wilson 95%)",
            "Kendall tau",
            "selected bias",
            "regret",
            "mean train frac",
        ]
        rows = []
        for regime, s in main["regimes"].items():
            # Train fraction is protocol-level and seed-independent; read one seed.
            seed_file = (
                ROOT / "results" / "synthetic" / "main" / regime / "seed_1000.json"
            )
            train_frac = {}
            if seed_file.exists():
                seed = json.loads(seed_file.read_text(encoding="utf-8"))
                for p, v in seed["protocols"].items():
                    train_frac[p] = v["fold_summary"]["mean_train_frac"]
            for p, v in s["protocols"].items():
                if v.get("n", 0) == 0:
                    continue
                bqr_flags = [
                    row["bottom_quartile"]
                    for row in s["seed_metrics"]
                    if row["protocol"] == p
                ]
                worst_flags = [
                    row["worst"] for row in s["seed_metrics"] if row["protocol"] == p
                ]
                n_models = len(s["truth"]["models"])
                bottom_half_flags = [
                    row["selected_rank"] > n_models / 2
                    for row in s["seed_metrics"]
                    if row["protocol"] == p
                ]
                rows.append(
                    [
                        regime,
                        p,
                        _wilson_from_flags(bqr_flags, 2),
                        _wilson_from_flags(bottom_half_flags, 2),
                        _wilson_from_flags(worst_flags, 2),
                        _ci(v["kendall_tau"], 2),
                        _ci(v["selected_bias"], 4),
                        _ci(v["regret"], 4),
                        f"{train_frac.get(p, float('nan')):.2f}",
                    ]
                )
        _write("main", header, rows)

        header = ["regime", "model", "true IC", "SE", "rank", "bottom-quartile width"]
        rows = []
        for regime, s in main["regimes"].items():
            for m in s["truth"]["models"]:
                rows.append(
                    [
                        regime,
                        m,
                        f"{s['truth']['ic'][m]:+.4f}",
                        f"{s['truth']['se'][m]:.4f}",
                        s["truth"]["rank"][m],
                        s["truth"]["bottom_quartile_width"],
                    ]
                )
        _write("truth", header, rows)

    sens = _load("sensitivity_h20_high.json")
    if sens:
        header = [
            "purge",
            "embargo",
            "BQR",
            "Kendall tau",
            "selected bias",
            "leaky-model bias",
            "leaky − fast CV",
            "regret",
            "worst regret",
            "train frac",
        ]
        rows = [
            [
                c["purge"],
                c["embargo"],
                _wilson_from_mean(c["bottom_quartile_rate"]["mean"], c["n"], 2),
                _ci(c["kendall_tau"], 2),
                _ci(c["selected_bias"], 4),
                _ci(c["leaky_bias"], 4),
                _ci(c["leaky_minus_fast"], 4),
                _ci(c["regret"], 4),
                f"{c['regret']['worst']:+.4f}",
                f"{c['mean_train_frac']:.2f}",
            ]
            for c in sens["cells"]
        ]
        _write("sensitivity_h20_high", header, rows)

    null = _load("null_summary.json")
    if null:
        header = ["regime", "protocol", "model", "mean null CV IC", "p95", "max"]
        rows = []
        for regime, data in null.items():
            for p, pdata in data["protocols"].items():
                for m, mdata in pdata["by_model"].items():
                    rows.append(
                        [
                            regime,
                            p,
                            m,
                            f"{mdata['mean']:+.4f}",
                            f"{mdata['p95']:+.4f}",
                            f"{mdata['max']:+.4f}",
                        ]
                    )
        _write("null", header, rows)

    inj = _load("injection_summary.json")
    if inj:
        header = [
            "variant",
            "BQR",
            "selected bias vs truth",
            "CV-holdout gap (selected)",
            "null CV mean",
            "null holdout mean",
        ]
        rows = []
        for v, d in inj["variants"].items():
            ns = (inj.get("null_screen") or {}).get(v, {})
            rows.append(
                [
                    v,
                    _ci(d.get("bottom_quartile_rate"), 2)
                    if d.get("bottom_quartile_rate")
                    else "not comparable",
                    _ci(d.get("selected_bias"), 4)
                    if d.get("selected_bias")
                    else "not comparable",
                    _ci(d["selected_bias_same_path"], 4),
                    f"{ns.get('cv_mean', float('nan')):+.4f}",
                    f"{ns.get('holdout_mean', float('nan')):+.4f}",
                ]
            )
        _write("injections", header, rows)

    real = _load("real_summary.json")
    if real:
        header = [
            "horizon",
            "protocol",
            "selected",
            "CV",
            "holdout IC",
            "holdout rank",
            "P(bottom quartile)",
            "regret",
            "tau [95%]",
            "CV-holdout gap",
        ]
        rows = []
        for hname, data in real.items():
            for p, v in data["protocols"].items():
                rows.append(
                    [
                        data["horizon"],
                        p,
                        v["selected"],
                        f"{v['selected_cv']:+.4f}",
                        f"{v['selected_holdout_ic']:+.4f}",
                        v["selected_holdout_rank"],
                        f"{v['selected_prob_bottom_quartile']:.2f}",
                        f"{v['regret']:+.4f}",
                        f"{v['kendall_tau']['point']:+.2f} "
                        f"[{v['kendall_tau']['ci_lo']:+.2f}, {v['kendall_tau']['ci_hi']:+.2f}]",
                        f"{v['cv_holdout_gap']:+.4f}",
                    ]
                )
        _write("real", header, rows)

        header = [
            "horizon",
            "model",
            "holdout IC",
            "95% CI",
            "point rank",
            "P(top)",
            "P(bottom quartile)",
        ]
        rows = []
        for hname, data in real.items():
            for m, t in data["model_table"].items():
                rows.append(
                    [
                        data["horizon"],
                        m,
                        f"{t['holdout_ic']:+.4f}",
                        f"[{t['holdout_ic_ci'][0]:+.4f}, {t['holdout_ic_ci'][1]:+.4f}]",
                        t["point_rank"],
                        f"{t['prob_top']:.2f}",
                        f"{t['prob_bottom_quartile']:.2f}",
                    ]
                )
        _write("real_models", header, rows)

    cap = ROOT / "results" / "synthetic" / "capacity" / "summary.json"
    if cap.exists():
        data = json.loads(cap.read_text(encoding="utf-8"))
        header = [
            "variant",
            "naive CV",
            "purged CV",
            "holdout IC",
            "naive gap",
            "purged gap",
        ]
        rows = [
            [
                name,
                f"{d['naive_cv_mean']:+.4f}",
                f"{d['purged_cv_mean']:+.4f}",
                f"{d['holdout_mean']:+.4f}",
                f"{d['naive_gap_mean']:+.4f}",
                f"{d['purged_gap_mean']:+.4f}",
            ]
            for name, d in data.items()
        ]
        _write("capacity", header, rows)

    print("tables written to", OUT)


if __name__ == "__main__":
    main()
