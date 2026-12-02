"""Aggregation and uncertainty for the protocol benchmark."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np
from scipy.stats import kendalltau

from .metrics import bootstrap_ci, rank_desc


def bottom_quartile_width(n_models: int) -> int:
    return max(1, n_models // 4)


def is_bottom_quartile(rank: int, n_models: int) -> bool:
    return rank > n_models - bottom_quartile_width(n_models)


def _model_order(result: dict, protocol: str) -> list[str]:
    """Truth draws carry only holdout_ic; selection draws carry protocols."""
    if "protocols" in result and protocol in result["protocols"]:
        return list(result["protocols"][protocol]["model_order"])
    if "holdout_ic" in result:
        return list(result["holdout_ic"].keys())
    raise KeyError("cannot infer model order from result")


def compute_truth(results: list[dict], protocol: str = "naive_kfold") -> dict:
    """Population true IC per model: mean holdout IC over independent paths."""
    if not results:
        raise ValueError("no results")
    models = _model_order(results[0], protocol)
    per_seed = {
        m: np.array([r["holdout_ic"][m] for r in results], dtype=float) for m in models
    }
    mean = {m: float(np.mean(v)) for m, v in per_seed.items()}
    se = {
        m: float(np.std(v, ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")
        for m, v in per_seed.items()
    }
    ranks = rank_desc(np.array([mean[m] for m in models]))
    return {
        "models": models,
        "ic": mean,
        "se": se,
        "rank": {m: int(r) for m, r in zip(models, ranks)},
        "n_seeds": len(results),
        "per_seed": per_seed,
        "bottom_quartile_width": bottom_quartile_width(len(models)),
    }


def truth_bootstrap(
    results: list[dict],
    n_boot: int = 2_000,
    seed: int = 0,
    protocol: str = "naive_kfold",
) -> dict:
    """Bootstrap the truth over independent paths.

    This answers a different question from the main-seed CI: how much of the
    apparent bottom-quartile assignment is an artefact of finite truth draws?
    """
    if not results:
        raise ValueError("no results")
    models = _model_order(results[0], protocol)
    per_seed = np.array(
        [[r["holdout_ic"][m] for m in models] for r in results], dtype=float
    )
    n_seeds, n_models = per_seed.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
    boot_ic = per_seed[idx].mean(axis=1)
    boot_rank = np.vstack([rank_desc(row) for row in boot_ic])
    width = bottom_quartile_width(n_models)
    boot_bottom = boot_rank > n_models - width
    return {
        "models": models,
        "ic": boot_ic,
        "rank": boot_rank,
        "bottom": boot_bottom,
        "n_boot": n_boot,
    }


def bottom_quartile_under_truth(selected_indices: np.ndarray, truth_boot: dict) -> dict:
    """BQR distribution when the truth ranking is itself bootstrapped."""
    selected_indices = np.asarray(selected_indices, dtype=int)
    if selected_indices.size == 0:
        return {"p05": float("nan"), "p50": float("nan"), "p95": float("nan")}
    per_boot = truth_boot["bottom"][:, selected_indices].mean(axis=1)
    lo, mid, hi = np.quantile(per_boot, [0.05, 0.50, 0.95])
    return {"p05": float(lo), "p50": float(mid), "p95": float(hi)}


def paired_rate_difference(
    metrics_a: list[dict],
    metrics_b: list[dict],
    field: str = "bottom_quartile",
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict:
    """Paired difference between two protocols on the same seeds."""
    a = {int(m["seed"]): float(m[field]) for m in metrics_a}
    b = {int(m["seed"]): float(m[field]) for m in metrics_b}
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    diff = np.array([a[s] - b[s] for s in seeds], dtype=float)
    mean, lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n_pairs": len(seeds)}


def protocol_seed_metrics(
    result: dict,
    truth: dict,
    protocol: str,
    truth_boot: dict | None = None,
) -> dict:
    models = result["protocols"][protocol]["model_order"]
    scores = np.array([result["protocols"][protocol]["scores"][m] for m in models])
    truth_ic = np.array([truth["ic"][m] for m in models])
    truth_rank = np.array([truth["rank"][m] for m in models])
    cv_rank = rank_desc(scores)
    selected_idx = int(np.argmax(scores))
    selected = models[selected_idx]
    selected_rank = int(truth_rank[selected_idx])
    best_truth = float(np.max(truth_ic))
    tau = float(kendalltau(scores, truth_ic).statistic)
    n_models = len(models)
    bottom_prob = (
        float(truth_boot["bottom"][:, selected_idx].mean())
        if truth_boot is not None
        else float("nan")
    )
    return {
        "seed": int(result["seed"]),
        "protocol": protocol,
        "models": models,
        "scores": scores.tolist(),
        "cv_rank": cv_rank.tolist(),
        "truth_rank": truth_rank.tolist(),
        "tau": tau,
        "selected": selected,
        "selected_idx": selected_idx,
        "selected_cv": float(scores[selected_idx]),
        "selected_truth": float(truth_ic[selected_idx]),
        "selected_rank": selected_rank,
        "bottom_quartile": bool(is_bottom_quartile(selected_rank, n_models)),
        "bottom_prob": bottom_prob,
        "worst": bool(selected_rank == n_models),
        "regret": float(truth_ic[selected_idx] - best_truth),
        "selected_bias": float(scores[selected_idx] - truth_ic[selected_idx]),
        "selected_bias_same_path": float(
            scores[selected_idx] - result["holdout_ic"][selected]
        ),
        "mean_bias": float(np.mean(scores - truth_ic)),
        "bias_by_model": {m: float(s - t) for m, s, t in zip(models, scores, truth_ic)},
    }


def _rate_summary(flags: np.ndarray, seed: int = 0) -> dict:
    flags = np.asarray(flags, dtype=float)
    mean, lo, hi = bootstrap_ci(flags, n_boot=10_000, seed=seed)
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n": int(flags.size)}


def _mean_summary(values: np.ndarray, seed: int = 0) -> dict:
    values = np.asarray(values, dtype=float)
    mean, lo, hi = bootstrap_ci(values, n_boot=10_000, seed=seed)
    return {
        "mean": mean,
        "ci_lo": lo,
        "ci_hi": hi,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "n": int(values.size),
    }


def aggregate_protocol(
    seed_metrics: Iterable[dict],
    protocol: str,
    truth: dict,
    truth_boot: dict | None = None,
) -> dict:
    rows = [m for m in seed_metrics if m["protocol"] == protocol]
    if not rows:
        return {"protocol": protocol, "n": 0}
    n_models = len(truth["models"])
    bottom = np.array([r["bottom_quartile"] for r in rows], dtype=float)
    bottom_half = np.array(
        [r["selected_rank"] > n_models / 2 for r in rows], dtype=float
    )
    worst = np.array([r["worst"] for r in rows], dtype=float)
    tau = np.array([r["tau"] for r in rows], dtype=float)
    regret = np.array([r["regret"] for r in rows], dtype=float)
    selected_bias = np.array([r["selected_bias"] for r in rows], dtype=float)
    same_path_bias = np.array([r["selected_bias_same_path"] for r in rows], dtype=float)
    mean_bias = np.array([r["mean_bias"] for r in rows], dtype=float)
    selected_ranks = np.array([r["selected_rank"] for r in rows], dtype=int)
    selected_idx = np.array([r["selected_idx"] for r in rows], dtype=int)
    bottom_prob = np.array([r["bottom_prob"] for r in rows], dtype=float)
    freq = Counter(r["selected"] for r in rows)
    bias_by_model = {
        m: float(np.mean([r["bias_by_model"][m] for r in rows]))
        for m in truth["models"]
    }
    return {
        "protocol": protocol,
        "n": len(rows),
        "bottom_quartile_rate": _rate_summary(bottom),
        "bottom_half_rate": _rate_summary(bottom_half),
        "bottom_quartile_rate_truth": (
            bottom_quartile_under_truth(selected_idx, truth_boot)
            if truth_boot is not None
            else None
        ),
        "mean_bottom_prob": float(np.nanmean(bottom_prob)),
        "worst_model_rate": _rate_summary(worst),
        "kendall_tau": _mean_summary(tau),
        "regret": _mean_summary(regret),
        "selected_bias": _mean_summary(selected_bias),
        "selected_bias_same_path": _mean_summary(same_path_bias),
        "mean_bias": _mean_summary(mean_bias),
        "selected_rank_mean": float(selected_ranks.mean()),
        "selected_rank_hist": {
            str(k): int(v) for k, v in sorted(Counter(selected_ranks).items())
        },
        "selection_frequency": {m: int(freq.get(m, 0)) for m in truth["models"]},
        "bias_by_model": bias_by_model,
    }


def summarize_regime(
    results: list[dict],
    protocols: tuple[str, ...],
    regime_key: str,
    truth_results: list[dict] | None = None,
) -> dict:
    truth_source = results if truth_results is None else truth_results
    truth = compute_truth(truth_source)
    truth_boot = truth_bootstrap(truth_source, n_boot=2_000, seed=12345)
    seed_metrics = []
    for r in results:
        for p in protocols:
            if p in r["protocols"]:
                seed_metrics.append(
                    protocol_seed_metrics(r, truth, p, truth_boot=truth_boot)
                )
    contrasts = {}
    for a, b in (
        ("naive_kfold", "purged_kfold"),
        ("naive_kfold", "cpcv"),
        ("naive_kfold", "walk_forward"),
        ("naive_kfold", "naive_day_kfold"),
        ("walk_forward", "walk_forward_purged"),
    ):
        ma = [m for m in seed_metrics if m["protocol"] == a]
        mb = [m for m in seed_metrics if m["protocol"] == b]
        if ma and mb:
            contrasts[f"{a}_minus_{b}"] = {
                "bottom_quartile": paired_rate_difference(ma, mb, "bottom_quartile"),
                "tau": paired_rate_difference(ma, mb, "tau"),
                "regret": paired_rate_difference(ma, mb, "regret"),
            }
    return {
        "regime": regime_key,
        "n_seeds": len(results),
        "truth": {
            "models": truth["models"],
            "ic": truth["ic"],
            "se": truth["se"],
            "rank": truth["rank"],
            "bottom_quartile_width": truth["bottom_quartile_width"],
        },
        "protocols": {
            p: aggregate_protocol(seed_metrics, p, truth, truth_boot=truth_boot)
            for p in protocols
        },
        "contrasts": contrasts,
        "seed_metrics": seed_metrics,
    }


def pool_regimes(
    regime_summaries: dict[str, dict],
    protocols: tuple[str, ...],
) -> dict:
    """Descriptive pooling across the fixed regime design."""
    all_metrics: list[dict] = []
    for key, summary in regime_summaries.items():
        for row in summary["seed_metrics"]:
            row = dict(row)
            row["regime"] = key
            all_metrics.append(row)
    # Truth is regime-specific; pooling tau/regret is still meaningful because
    # each row is normalised within its own regime.
    pooled = {}
    for p in protocols:
        rows = [r for r in all_metrics if r["protocol"] == p]
        if not rows:
            continue
        bottom = np.array([r["bottom_quartile"] for r in rows], dtype=float)
        worst = np.array([r["worst"] for r in rows], dtype=float)
        tau = np.array([r["tau"] for r in rows], dtype=float)
        regret = np.array([r["regret"] for r in rows], dtype=float)
        pooled[p] = {
            "bottom_quartile_rate": _rate_summary(bottom),
            "worst_model_rate": _rate_summary(worst),
            "kendall_tau": _mean_summary(tau),
            "regret": _mean_summary(regret),
            "n": len(rows),
        }
    return pooled
