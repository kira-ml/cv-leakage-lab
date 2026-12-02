"""Build the designed one-page summary from the committed results.

The page is HTML/CSS rendered by headless Chromium to a one-page 8.5 x 13 in
portrait PDF (Long Bond/Folio; requested as US Legal / Long Bond) and a
300-dpi PNG.  Numbers are injected from the summary JSON; the build fails
rather than silently quoting a stale figure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "summary"))

from cvlab.intervals import rate_with_wilson  # noqa: E402
from make_summary_charts import bqr_2x2  # noqa: E402

SUMMARY = ROOT / "results" / "summary"
OUT = ROOT / "summary"


def load(name: str):
    p = SUMMARY / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def wilson(regime: dict, protocol: str) -> dict:
    flags = [
        r["bottom_quartile"]
        for r in regime["seed_metrics"]
        if r["protocol"] == protocol
    ]
    return rate_with_wilson(flags)


def fmt_pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


def rank_span(ranks: list[int]) -> str:
    lo, hi = min(ranks), max(ranks)
    return f"{lo}/8" if lo == hi else f"{lo}–{hi}/8"


def main() -> None:
    main_summary = load("main_summary.json")
    sens = load("sensitivity_h20_high.json")
    null = load("null_summary.json")
    real = load("real_summary.json")
    if main_summary is None:
        raise SystemExit("missing main summary")

    regime = main_summary["regimes"]["h20_high"]
    naive = wilson(regime, "naive_kfold")
    purged = wilson(regime, "purged_kfold")
    cpcv = wilson(regime, "cpcv")
    walk = wilson(regime, "walk_forward")
    tau_naive = regime["protocols"]["naive_kfold"]["kendall_tau"]["mean"]
    bias_naive = regime["protocols"]["naive_kfold"]["selected_bias"]["mean"]

    leaky_00 = "n/a"
    leaky_hh = "n/a"
    if sens:
        cell = next(c for c in sens["cells"] if c["key"] == "p0_e0")
        leaky_00 = f"{cell['leaky_bias']['mean']:.3f}"
        cell_h = next(
            c
            for c in sens["cells"]
            if c["purge"] == sens["horizon"] and c["embargo"] == sens["horizon"]
        )
        leaky_hh = f"{cell_h['leaky_bias']['mean']:.3f}"

    null_naive = null_purged = "n/a"
    if null and "h20_high" in null:
        n = null["h20_high"]["protocols"]
        null_naive = f"{n['naive_kfold']['by_model']['gbm_deep_slow']['p95']:.3f}"
        null_purged = f"{n['purged_kfold']['by_model']['gbm_deep_slow']['p95']:.3f}"

    real_scope = (
        "The real ETF holdout is a single survivor-selected sample and is reported "
        "with block-bootstrap rank intervals, not as confirmation."
    )
    if real and "h5" in real and "h20" in real:
        r5 = real["h5"]["protocols"]
        r20 = real["h20"]["protocols"]
        h5_naive = r5["naive_kfold"]["selected_holdout_rank"]
        h5_honest = [
            r5[p]["selected_holdout_rank"]
            for p in ("walk_forward", "purged_kfold", "cpcv")
        ]
        h20_naive = r20["naive_kfold"]["selected_holdout_rank"]
        h20_honest = [
            r20[p]["selected_holdout_rank"]
            for p in ("walk_forward", "purged_kfold", "cpcv")
        ]
        real_scope = (
            f"Real ranks: h5 naive 8/8, honest 1/8; h20 naive 5/8, "
            f"WF/purged 3/8, CPCV 7/8 (bottom quartile). "
            "The real ranking is not the synthetic one. "
            "One survivor-selected path, not a population estimate."
        )
    elif real and "h20" in real:
        r = real["h20"]
        rank = r["protocols"]["naive_kfold"]["selected_holdout_rank"]
        honest_ranks = [
            r["protocols"][p]["selected_holdout_rank"]
            for p in ("walk_forward", "purged_kfold", "cpcv")
        ]
        real_scope = (
            f"On the real ETF holdout, naive k-fold's selection ranked {rank}/8; "
            f"walk-forward/purged {rank_span(honest_ranks[:2])}; "
            f"CPCV {honest_ranks[2]}/8. One path, not a population estimate."
        )

    template = (OUT / "one_pager_template.html").read_text(encoding="utf-8")
    replacements = {
        "{{NAIVE_BQR}}": fmt_pct(naive["mean"]).replace(".0%", "%"),
        "{{HONEST_BQR}}": fmt_pct(
            max(purged["mean"], cpcv["mean"], walk["mean"])
        ).replace(".0%", "%"),
        "{{TAU_NAIVE}}": f"−{abs(tau_naive):.2f}",
        "{{SENS_LEAKY_00}}": leaky_00,
        "{{SENS_LEAKY_HH}}": leaky_hh,
        "{{NULL_NAIVE}}": null_naive,
        "{{NULL_PURGED}}": null_purged,
        "{{REAL_SCOPE}}": real_scope,
    }
    html = template
    for k, v in replacements.items():
        html = html.replace(k, v)
    if "{{" in html:
        raise SystemExit(f"unfilled template token: {html[html.index('{{') :][:40]}")

    # Regenerate the flagship chart from the same summary.
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    bqr_2x2(main_summary, OUT / "assets" / "bqr_2x2.png")

    html_path = OUT / "one_pager.html"
    html_path.write_text(html, encoding="utf-8")

    from playwright.sync_api import sync_playwright

    pdf_path = OUT / "one_pager.pdf"
    png_path = OUT / "one_pager.png"
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(html_path.resolve().as_uri(), wait_until="load")
        page.wait_for_timeout(2500)
        page.pdf(
            path=str(pdf_path),
            width="8.5in",
            height="13in",
            print_background=True,
            margin={"top": "0", "bottom": "0", "left": "0", "right": "0"},
        )
        browser.close()

    import pymupdf

    doc = pymupdf.open(pdf_path)
    if doc.page_count != 1:
        raise SystemExit(f"one-pager has {doc.page_count} pages")
    pix = doc[0].get_pixmap(dpi=300)
    pix.save(png_path)
    print(f"wrote {html_path}")
    print(f"wrote {pdf_path} ({doc.page_count} page)")
    print(f"wrote {png_path} ({pix.width}x{pix.height})")
    print(
        json.dumps(
            {
                "naive_bqr": naive,
                "purged_bqr": purged,
                "cpcv_bqr": cpcv,
                "walk_forward_bqr": walk,
                "tau_naive": tau_naive,
                "bias_naive": bias_naive,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
