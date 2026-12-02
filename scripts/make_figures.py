"""Generate all report figures from committed summaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cvlab import plotting  # noqa: E402

SUMMARY = ROOT / "results" / "summary"
FIGURES = ROOT / "figures"


def _load(name: str):
    path = SUMMARY / name
    if not path.exists():
        print(f"skip (missing): {path}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    main = _load("main_summary.json")
    if main:
        plotting.fig_rank_reversal(main, FIGURES / "fig01_rank_reversal.png")
        plotting.fig_tau(main, FIGURES / "fig02_kendall_tau.png")
        plotting.fig_leaky_bias(main, "gbm_deep_slow", FIGURES / "fig03_leaky_bias.png")
        plotting.fig_truth(main, FIGURES / "fig04_truth_ranking.png")

    sens = _load("sensitivity_h20_high.json")
    if sens:
        plotting.fig_sensitivity(sens, FIGURES / "fig05_purge_embargo_heatmap.png")

    null = _load("null_summary.json")
    if null:
        plotting.fig_null(null, "gbm_deep_slow", FIGURES / "fig06_null_floor.png")

    inj = _load("injection_summary.json")
    if inj:
        plotting.fig_injections(inj, FIGURES / "fig07_injected_leaks.png")

    real = _load("real_summary.json")
    if real:
        plotting.fig_real(real, FIGURES / "fig08_real_holdout.png")

    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
