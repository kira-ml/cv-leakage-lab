"""Publication-quality figures from the committed result summaries."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
    }
)

HEADLINE = ("naive_kfold", "walk_forward", "purged_kfold", "cpcv")
ALL = (
    "naive_kfold",
    "naive_day_kfold",
    "walk_forward",
    "walk_forward_purged",
    "purged_kfold",
    "cpcv",
)
LABELS = {
    "naive_kfold": "Naive k-fold",
    "naive_day_kfold": "Naive day k-fold",
    "walk_forward": "Walk-forward",
    "walk_forward_purged": "Walk-forward + purge",
    "purged_kfold": "Purged k-fold",
    "cpcv": "CPCV",
}
COLORS = {
    "naive_kfold": "#b2182b",
    "naive_day_kfold": "#ef8a62",
    "walk_forward": "#4d4d4d",
    "walk_forward_purged": "#999999",
    "purged_kfold": "#2166ac",
    "cpcv": "#1b7837",
}
REGIME_TITLES = {
    "h20_high": "h = 20, persistent nuisance",
    "h20_low": "h = 20, fast nuisance",
    "h5_high": "h = 5, persistent nuisance",
    "h5_low": "h = 5, fast nuisance",
}
REGIME_ORDER = (("h20_low", "h20_high"), ("h5_low", "h5_high"))


def _bar_panel(ax, summary, protocols, field, lower, upper, ylabel, ylim=None):
    from .intervals import rate_with_wilson

    means, los, his = [], [], []
    for p in protocols:
        if field == "bottom_quartile_rate":
            flags = [
                r["bottom_quartile"]
                for r in summary["seed_metrics"]
                if r["protocol"] == p
            ]
            w = rate_with_wilson(flags)
            means.append(w["mean"])
            los.append(w["wilson_lo"])
            his.append(w["wilson_hi"])
        else:
            d = summary["protocols"][p][field]
            means.append(d["mean"])
            los.append(d["ci_lo"])
            his.append(d["ci_hi"])
    x = np.arange(len(protocols))
    ax.bar(x, means, color=[COLORS[p] for p in protocols], width=0.66)
    ax.errorbar(
        x,
        means,
        yerr=np.maximum(
            np.vstack(
                [
                    np.array(means) - np.array(los),
                    np.array(his) - np.array(means),
                ]
            ),
            0.0,
        ),
        fmt="none",
        ecolor="black",
        capsize=3,
        lw=0.9,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[p] for p in protocols], rotation=22, ha="right")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)


def fig_rank_reversal(summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.0), sharey=True)
    for row, pair in enumerate(REGIME_ORDER):
        for col, regime in enumerate(pair):
            ax = axes[row, col]
            s = summary["regimes"][regime]
            _bar_panel(
                ax,
                s,
                HEADLINE,
                "bottom_quartile_rate",
                None,
                None,
                "P(selected in true bottom quartile)",
                ylim=(0, 1.05),
            )
            ax.axhline(0.25, ls="--", lw=0.8, color="#777777")
            ax.set_title(REGIME_TITLES[regime] + f"  (n={s['n_seeds']})")
    fig.suptitle(
        "Rank reversal: how often each protocol selects a truly bottom-quartile model",
        y=0.995,
        fontsize=11,
    )
    fig.text(
        0.01,
        0.005,
        "Dashed line: 0.25, the rate of a uniformly random choice among 8 models. "
        "Bars are means; whiskers are Wilson 95% intervals over 30 paths.",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_tau(summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.0), sharey=True)
    for row, pair in enumerate(REGIME_ORDER):
        for col, regime in enumerate(pair):
            ax = axes[row, col]
            s = summary["regimes"][regime]
            _bar_panel(
                ax,
                s,
                HEADLINE,
                "kendall_tau",
                None,
                None,
                "Kendall tau vs truth",
                ylim=(-0.8, 1.0),
            )
            ax.axhline(0.0, lw=0.8, color="black")
            ax.set_title(REGIME_TITLES[regime] + f"  (n={s['n_seeds']})")
    fig.suptitle(
        "Rank agreement between the protocol's CV ranking and the truth",
        y=0.995,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_leaky_bias(summary: dict, model: str, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.0), sharey=True)
    for row, pair in enumerate(REGIME_ORDER):
        for col, regime in enumerate(pair):
            ax = axes[row, col]
            s = summary["regimes"][regime]
            protocols = HEADLINE
            vals = [s["protocols"][p]["bias_by_model"][model] for p in protocols]
            x = np.arange(len(protocols))
            ax.bar(x, vals, color=[COLORS[p] for p in protocols], width=0.66)
            ax.axhline(0.0, lw=0.8, color="black")
            ax.set_xticks(x)
            ax.set_xticklabels([LABELS[p] for p in protocols], rotation=22, ha="right")
            ax.set_ylabel("CV IC - true IC")
            ax.set_title(REGIME_TITLES[regime])
    fig.suptitle(
        f"Optimism for the leak-prone model ({model}): mean CV score minus true IC",
        y=0.995,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_sensitivity(summary: dict, path: Path) -> None:
    cells = summary["cells"]
    purges = sorted({c["purge"] for c in cells})
    embargoes = sorted({c["embargo"] for c in cells})
    value = np.zeros((len(purges), len(embargoes)))
    for c in cells:
        value[purges.index(c["purge"]), embargoes.index(c["embargo"])] = c[
            "leaky_bias"
        ]["mean"]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    vmax = max(0.01, float(value.max()))
    im = ax.imshow(value, cmap="Reds", vmin=0, vmax=vmax, aspect="auto")
    for i in range(len(purges)):
        for j in range(len(embargoes)):
            ax.text(
                j,
                i,
                f"{value[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if value[i, j] > 0.55 * vmax else "black",
            )
    ax.set_xticks(range(len(embargoes)))
    ax.set_yticks(range(len(purges)))
    ax.set_xticklabels([str(e) for e in embargoes])
    ax.set_yticklabels([str(p) for p in purges])
    ax.set_xlabel("Embargo (days)")
    ax.set_ylabel("Purge (days)")
    h = summary["horizon"]
    if h in purges and h in embargoes:
        i, j = purges.index(h), embargoes.index(h)
        ax.add_patch(
            mpl.patches.Rectangle(
                (j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#1b7837", lw=2.2
            )
        )
    ax.set_title(
        f"Leak-prone model CV optimism (CV − true IC)\n"
        f"h={h}, persistent nuisance ({summary['n_seeds']} paths); "
        "BQR = 0 in every cell",
        fontsize=8.5,
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="CV − true IC")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_null(null_summary: dict, model: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    regimes = sorted(null_summary)
    width = 0.8 / len(regimes)
    for i, regime in enumerate(regimes):
        protocols = [p for p in HEADLINE if p in null_summary[regime]["protocols"]]
        vals = [
            [
                null_summary[regime]["protocols"][p]["by_model"][model]["mean"],
                null_summary[regime]["protocols"][p]["by_model"][model]["p95"],
            ]
            for p in protocols
        ]
        x = np.arange(len(protocols)) + (i - 0.5 * (len(regimes) - 1)) * width
        ax.bar(
            x,
            [v[0] for v in vals],
            width=width * 0.9,
            label=REGIME_TITLES[regime],
        )
        ax.scatter(x, [v[1] for v in vals], marker="_", s=60, color="black", zorder=3)
    protocols = [p for p in HEADLINE if p in null_summary[regimes[0]]["protocols"]]
    ax.set_xticks(np.arange(len(protocols)))
    ax.set_xticklabels([LABELS[p] for p in protocols], rotation=18, ha="right")
    ax.axhline(0.0, lw=0.8, color="black")
    ax.set_ylabel("Null CV IC")
    ax.set_title(
        f"Zero-signal leakage floor for {model}\n"
        "Bars: mean; ticks: 95th percentile across null paths"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_injections(inj: dict, path: Path) -> None:
    variants = ("baseline", "scaler_full", "screen_full")
    labels = {
        "baseline": "Honest\npurged k-fold",
        "scaler_full": "Full-sample\nscaler",
        "screen_full": "Full-sample\nscreen",
    }
    means, los, his = [], [], []
    for v in variants:
        d = inj["variants"][v]["selected_bias_same_path"]
        means.append(d["mean"])
        los.append(d["ci_lo"])
        his.append(d["ci_hi"])
    if inj.get("null_screen"):
        ns = inj["null_screen"]["screen_full"]
        means.append(ns["cv_mean"] - ns["holdout_mean"])
        los.append(np.nan)
        his.append(np.nan)
        labels["null_screen"] = "Screen on\nzero signal"
        xlabels = [
            labels["baseline"],
            labels["scaler_full"],
            labels["screen_full"],
            labels["null_screen"],
        ]
    else:
        xlabels = [labels[v] for v in variants]
    x = np.arange(len(means))
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.bar(
        x,
        means,
        color=["#2166ac", "#92c5de", "#b2182b", "#f4a582"][: len(x)],
        width=0.62,
    )
    valid = np.isfinite(los)
    ax.errorbar(
        x[valid],
        np.array(means)[valid],
        yerr=[
            np.array(means)[valid] - np.array(los)[valid],
            np.array(his)[valid] - np.array(means)[valid],
        ],
        fmt="none",
        ecolor="black",
        capsize=3,
        lw=0.9,
    )
    ax.axhline(0.0, lw=0.8, color="black")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_ylabel("CV IC - holdout IC (selected model)")
    ax.set_title("Injected leaks: the CV-holdout gap they create")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_real(real: dict, path: Path) -> None:
    horizons = sorted(real, key=lambda x: int(x[1:]))
    fig, axes = plt.subplots(
        1, len(horizons), figsize=(4.6 * len(horizons), 4.2), sharey=False
    )
    if len(horizons) == 1:
        axes = [axes]
    for ax, hname in zip(axes, horizons):
        data = real[hname]
        models = data["models"]
        table = data["model_table"]
        order = sorted(models, key=lambda m: table[m]["holdout_ic"])
        y = np.arange(len(order))
        vals = np.array([table[m]["holdout_ic"] for m in order])
        los = np.array([table[m]["holdout_ic_ci"][0] for m in order])
        his = np.array([table[m]["holdout_ic_ci"][1] for m in order])
        ax.errorbar(
            vals,
            y,
            xerr=[vals - los, his - vals],
            fmt="o",
            color="black",
            ms=4,
            lw=1,
            capsize=2,
        )
        ax.axvline(0.0, lw=0.8, color="#777777")
        ax.set_yticks(y)
        ax.set_yticklabels([m.replace("_", " ") for m in order], fontsize=7.5)
        ax.set_xlabel("Holdout IC (95% block bootstrap)")
        ax.set_title(f"Real data, h = {data['horizon']}")
        # Mark the four headline protocols; offset duplicates at the same model.
        headline = ("naive_kfold", "walk_forward", "purged_kfold", "cpcv")
        offsets = {
            "naive_kfold": 0.18,
            "walk_forward": 0.18,
            "purged_kfold": -0.18,
            "cpcv": 0.0,
        }
        for p in headline:
            selected = data["protocols"][p]["selected"]
            if selected in order:
                yy = order.index(selected) + offsets[p]
                ax.scatter(
                    table[selected]["holdout_ic"],
                    yy,
                    marker="D",
                    s=44,
                    color=COLORS.get(p, "black"),
                    edgecolor="white",
                    linewidth=0.4,
                    label=LABELS.get(p, p),
                    zorder=5,
                )
                ax.annotate(
                    LABELS.get(p, p),
                    (table[selected]["holdout_ic"], yy),
                    xytext=(5, 0),
                    textcoords="offset points",
                    fontsize=6.2,
                    va="center",
                    color=COLORS.get(p, "black"),
                )
        ax.set_ylim(-0.6, len(order) - 0.4)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("Real ETF holdout: model IC and protocol selections", y=1.02)
    fig.tight_layout(rect=(0, 0.08, 1, 0.98))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_truth(summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.0), sharex=False)
    for row, pair in enumerate(REGIME_ORDER):
        for col, regime in enumerate(pair):
            ax = axes[row, col]
            s = summary["regimes"][regime]
            models = s["truth"]["models"]
            ic = np.array([s["truth"]["ic"][m] for m in models])
            se = np.array([s["truth"]["se"][m] for m in models])
            order = np.argsort(ic)
            ax.errorbar(
                ic[order],
                np.arange(len(models)),
                xerr=1.96 * se[order],
                fmt="o",
                ms=4,
                color="black",
                capsize=2,
                lw=1,
            )
            ax.axvline(0.0, lw=0.8, color="#777777")
            ax.set_yticks(np.arange(len(models)))
            ax.set_yticklabels([models[i] for i in order], fontsize=7)
            ax.set_title(REGIME_TITLES[regime])
            ax.set_xlabel("True holdout IC (mean +/- 1.96 SE over 60 paths)")
    fig.suptitle("Population truth ranking by regime", y=0.995, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
