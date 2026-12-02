"""Audit the rendered one-pager against the committed result summaries.

Checks geometry, unresolved template tokens, shared-seed wording, and the
headline numbers that appear on the page. Run after `summary/build_one_pager.py`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary"
PDF = ROOT / "summary" / "one_pager.pdf"

FAILS: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(
        ("PASS  " if condition else "FAIL  ")
        + name
        + (f"  [{detail}]" if detail else "")
    )
    if not condition:
        FAILS.append(name)


def norm(text: str) -> str:
    text = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", text)


def main() -> None:
    if not PDF.exists():
        raise SystemExit(f"missing {PDF}")
    doc = pymupdf.open(PDF)
    check("one page", doc.page_count == 1, str(doc.page_count))
    page = doc[0]
    check(
        "US Legal / Long Bond width",
        abs(page.rect.width - 612) < 0.5,
        str(page.rect.width),
    )
    check(
        "US Legal / Long Bond height",
        abs(page.rect.height - 936) < 0.5,
        str(page.rect.height),
    )
    text = norm(page.get_text())
    check("no unresolved tokens", "{{" not in text and "}}" not in text)

    main_summary = json.loads(
        (SUMMARY / "main_summary.json").read_text(encoding="utf-8")
    )
    sens = json.loads(
        (SUMMARY / "sensitivity_h20_high.json").read_text(encoding="utf-8")
    )
    null = json.loads((SUMMARY / "null_summary.json").read_text(encoding="utf-8"))
    real = json.loads((SUMMARY / "real_summary.json").read_text(encoding="utf-8"))

    h20 = main_summary["regimes"]["h20_high"]["protocols"]
    check("naive BQR 100%", h20["naive_kfold"]["bottom_quartile_rate"]["mean"] == 1.0)
    check(
        "honest BQR 0%",
        max(
            h20[p]["bottom_quartile_rate"]["mean"]
            for p in ("walk_forward", "purged_kfold", "cpcv")
        )
        == 0.0,
    )
    tau = h20["naive_kfold"]["kendall_tau"]["mean"]
    check("naive tau rounds to -0.50", f"{tau:.2f}" == "-0.50", f"{tau:.4f}")

    cell00 = next(c for c in sens["cells"] if c["key"] == "p0_e0")
    cellhh = next(c for c in sens["cells"] if c["purge"] == 20 and c["embargo"] == 20)
    check("sensitivity leaky 0.005", f"{cell00['leaky_bias']['mean']:.3f}" == "0.005")
    check("sensitivity leaky 0.001", f"{cellhh['leaky_bias']['mean']:.3f}" == "0.001")

    n20 = null["h20_high"]["protocols"]
    check(
        "null naive p95 0.233",
        f"{n20['naive_kfold']['by_model']['gbm_deep_slow']['p95']:.3f}" == "0.233",
    )
    check(
        "null purged p95 0.016",
        f"{n20['purged_kfold']['by_model']['gbm_deep_slow']['p95']:.3f}" == "0.016",
    )

    h5 = real["h5"]["protocols"]
    h20r = real["h20"]["protocols"]
    honest5 = [
        h5[p]["selected_holdout_rank"] for p in ("walk_forward", "purged_kfold", "cpcv")
    ]
    honest20 = [
        h20r[p]["selected_holdout_rank"]
        for p in ("walk_forward", "purged_kfold", "cpcv")
    ]
    check("real h5 naive rank 8", h5["naive_kfold"]["selected_holdout_rank"] == 8)
    check("real h5 honest rank 1", set(honest5) == {1}, str(honest5))
    check("real h20 naive rank 5", h20r["naive_kfold"]["selected_holdout_rank"] == 5)
    check(
        "real h20 honest 3-7", (min(honest20), max(honest20)) == (3, 7), str(honest20)
    )

    for required in (
        "Overlapping Labels,",
        "Inverted Rankings",
        "same 60 across 4 regimes",
        "same 30 across 4 regimes",
        "29 tests",
        "100%",
        "0%",
        "-0.50",
        "0.233",
        "0.016",
        "0.005",
        "0.001",
        "picks 0/20",
        "88.6",
        "0.22",
        "+0.09",
        "+0.23",
        "naive 8/8",
        "1/8",
        "5/8",
        "3/8",
        "CPCV 7/8",
        "bottom quartile",
        "Real ranking differs",
        "not a zoo-wide rate",
        "BQR is a tail metric",
        "bottom-quartile candidate",
    ):
        check(f"text contains {required!r}", required in text)

    print(f"\n{len(FAILS)} failures")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
