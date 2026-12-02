"""Charts for the one-page research summary.

The summary's flagship exhibit is the 2x2 bottom-quartile selection rate.  It is
generated from the same summary JSON as the report, so the page cannot drift
from the evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary" / "main_summary.json"
OUT = ROOT / "summary" / "assets"

COLORS = {
    "naive_kfold": "#A33A2E",
    "walk_forward": "#5C6670",
    "purged_kfold": "#2C5F8A",
    "cpcv": "#2E6B54",
}
LABELS = {
    "naive_kfold": "Naive",
    "walk_forward": "WF",
    "purged_kfold": "Purged",
    "cpcv": "CPCV",
}
PROTOCOLS = ("naive_kfold", "walk_forward", "purged_kfold", "cpcv")
MARKERS = {
    "naive_kfold": "o",
    "walk_forward": "s",
    "purged_kfold": "D",
    "cpcv": "^",
}

mpl.rcParams.update(
    {
        "font.family": "Segoe UI",
        "font.size": 7.2,
        "axes.edgecolor": "#BDB5A6",
        "axes.linewidth": 0.6,
        "axes.labelcolor": "#2A3A42",
        "xtick.color": "#2A3A42",
        "ytick.color": "#68716C",
        "text.color": "#11212A",
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
    }
)


def _wilson(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    if k == 0:
        lo = 0.0
    if k == n:
        hi = 1.0
    return lo, hi


def _panel_stats(summary, regime, protocol):
    rows = [
        r
        for r in summary["regimes"][regime]["seed_metrics"]
        if r["protocol"] == protocol
    ]
    n = len(rows)
    k = int(sum(bool(r["bottom_quartile"]) for r in rows))
    lo, hi = _wilson(k, n)
    return k / n, lo, hi, k, n


def placeholder_summary() -> dict:
    regimes = {}
    pattern = {
        "h20_high": [1, 0, 0, 0],
        "h20_low": [0, 0, 0, 0],
        "h5_high": [1, 0, 0, 0],
        "h5_low": [0, 0, 0, 0],
    }
    for regime, vals in pattern.items():
        seed_metrics = []
        for p, v in zip(PROTOCOLS, vals):
            for _ in range(30):
                seed_metrics.append(
                    {
                        "protocol": p,
                        "bottom_quartile": bool(v),
                    }
                )
        regimes[regime] = {"seed_metrics": seed_metrics}
    return {"regimes": regimes}


def bqr_2x2(summary: dict, path: Path) -> None:
    """Forest plot of BQR by protocol and regime (name kept for the build API)."""
    rows = (
        ("h20_high", "h = 20  ·  persistent", "stress"),
        ("h5_high", "h = 5  ·  persistent", "stress"),
        ("h20_low", "h = 20  ·  fast control", "control"),
        ("h5_low", "h = 5  ·  fast control", "control"),
    )
    offsets = {
        "naive_kfold": -0.255,
        "walk_forward": -0.085,
        "purged_kfold": 0.085,
        "cpcv": 0.255,
    }

    fig, ax = plt.subplots(figsize=(6.9, 2.50))
    fig.subplots_adjust(left=0.205, right=0.985, top=0.82, bottom=0.17)

    for i, (regime, label, kind) in enumerate(rows):
        y = len(rows) - 1 - i
        for p in PROTOCOLS:
            mean, lo, hi, k, n = _panel_stats(summary, regime, p)
            yy = y + offsets[p]
            ax.plot(
                [lo, hi],
                [yy, yy],
                color=COLORS[p],
                lw=0.85,
                solid_capstyle="butt",
                zorder=3,
            )
            ax.plot(
                [lo, lo],
                [yy - 0.045, yy + 0.045],
                color=COLORS[p],
                lw=0.55,
                zorder=3,
            )
            ax.plot(
                [hi, hi],
                [yy - 0.045, yy + 0.045],
                color=COLORS[p],
                lw=0.55,
                zorder=3,
            )
            ax.scatter(
                [mean],
                [yy],
                s=16,
                marker=MARKERS[p],
                color=COLORS[p],
                edgecolor="white",
                linewidth=0.45,
                zorder=4,
            )
        ax.text(
            -0.055,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=6.9,
            color="#11212A" if kind == "stress" else "#7A7A72",
        )

    ax.axhline(1.5, color="#D6CFC0", lw=0.55, zorder=1)
    ax.axvline(0.25, color="#8B8578", lw=0.6, ls=(0, (2.2, 2.2)), zorder=1)
    ax.text(
        0.257,
        3.46,
        "random choice",
        fontsize=5.5,
        color="#7A7A72",
        ha="left",
        va="top",
        style="italic",
    )
    ax.annotate(
        "30/30",
        xy=(1.0, 3.255),
        xytext=(0.965, 3.42),
        fontsize=5.7,
        color=COLORS["naive_kfold"],
        ha="right",
        va="bottom",
    )

    ax.set_xlim(-0.015, 1.035)
    ax.set_ylim(-0.55, 3.62)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"], fontsize=6.3)
    ax.set_xlabel("bottom-quartile selection rate", fontsize=6.4, labelpad=3.2)
    ax.tick_params(axis="x", length=2.2, width=0.5, pad=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CFC7B8")
    ax.xaxis.grid(True, color="#DDD6C8", lw=0.45, alpha=0.85)
    ax.set_axisbelow(True)

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker=MARKERS[p],
            color="none",
            markerfacecolor=COLORS[p],
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=4.1,
            label={
                "naive_kfold": "Naive k-fold",
                "walk_forward": "Walk-forward",
                "purged_kfold": "Purged k-fold",
                "cpcv": "CPCV",
            }[p],
        )
        for p in PROTOCOLS
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=4,
        frameon=False,
        fontsize=6.3,
        handletextpad=0.35,
        columnspacing=1.35,
        borderaxespad=0.0,
    )
    fig.savefig(path, dpi=300, transparent=True)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(SUMMARY))
    ap.add_argument("--placeholder", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.placeholder:
        summary = placeholder_summary()
    else:
        summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    bqr_2x2(summary, out / "bqr_2x2.png")
    print(f"wrote {out / 'bqr_2x2.png'}")


if __name__ == "__main__":
    main()
