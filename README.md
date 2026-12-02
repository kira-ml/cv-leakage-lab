# cv-leakage-lab — Decision Reliability for Financial ML

### Overlapping labels, inverted rankings: a controlled stress test of validation-protocol reliability

[![tests](https://github.com/kira-ml/cv-leakage-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/kira-ml/cv-leakage-lab/actions/workflows/tests.yml)

- **Research focus:** decision reliability for financial ML — whether a
  validation protocol selects a model that is safe to deploy.
- **Started:** 2026-12-01
- **Question:** How much optimism and rank reversal does each validation protocol
  induce when labels overlap, and how large must purge/embargo be to stop it?
- **Scope:** a controlled synthetic mechanism test plus one real-data external
  check; the claims are bounded accordingly.
- **Data:** synthetic generator (no external data); 30 currently listed US ETFs
  from Yahoo Finance for the external check. Survivor-selected; disclosed.
- **Status:** GO for public presentation as a controlled stress test and
  diagnostic harness. The repository remains private until the owner makes the
  release switch; describe it as a stress test, not a benchmark or a new method.

## Research focus: Decision Reliability for Financial ML

The object of study is not cross-validation as a score estimator. It is the
**reliability of a validation protocol as a model-selection decision
instrument**. A protocol can have modest average bias and still select a model
that is genuinely bottom-quartile; that is the failure this project measures.

The primary decision metric is the **bottom-quartile selection rate (BQR)**,
paired with bottom-half and point worst-model rates, selected-model bias, mean bias,
regret, Kendall tau, and a truth-draw stability check. The full framing and the
model-risk checklist are in `docs/06_decision_reliability.md`.

**What is established.** Overlapping labels create dependence; shuffled CV
leaks; purging, embargo, and CPCV are standard responses (López de Prado 2018;
Kaufman et al. 2012; Kapoor & Narayanan 2023). This project does not claim a new
splitter or a new leakage mechanism.

**What this project adds.** A controlled, independent-truth stress test of the
selection decision; a separation of mean bias from selected-model bias; a
negative sizing result (once blocks are contiguous, BQR is flat and the
`h`-sized purge/embargo rule is not identified as necessary); evidence that
zero-signal null calibration detects absolute inflation, not rank reversal; a
real single-sample h5/h20 check; and a reproducible harness with 29 tests and
clean-clone CI.

Readers who already accept that shuffled CV leaks should focus on the
decision-level size of the failure, the BQR-versus-bottom-half distinction, and
the negative sizing result. The project is a stress test and diagnostic harness,
not a new splitter or a reliability benchmark.

## What this measures

The project separates two failures that are usually conflated:

1. **Optimism**: the CV score is higher than true out-of-sample performance.
2. **Rank reversal**: the protocol selects a model that is genuinely worse than
   the alternatives. This is the decision-relevant failure.

The primary estimand is the **bottom-quartile selection rate (BQR)**: the
probability that the protocol's selected model falls in the true bottom
quartile of the candidate ranking. The truth is estimated from 60 independent
draws of the synthetic generator per regime, disjoint from the 30 paths used
for model selection; the same 60 truth seeds and 30 selection seeds are reused
across the four regimes. Secondary metrics are bottom-half and point worst-model
selection rates, selected-model bias, mean bias, Kendall tau, and regret in IC
units.

## Design in one paragraph

A 2×2 synthetic design crosses label horizon (`h = 5, 20`) with nuisance-feature
persistence (`0.20, 0.99`). Eight fixed ridge/GBM candidates include a
parsimonious model on the signal features and a high-capacity model on
persistent nuisance features. Six protocols are compared: naive row k-fold,
walk-forward, purged + embargoed blocked k-fold, CPCV, plus two mechanism
ablations. The real track applies the same protocols and model families to a
30-ETF panel with a final chronological holdout (2022–2024) and a
block-bootstrapped arbiter.

## Headline result

In the `h = 20` persistent-nuisance stress case, naive row k-fold selected a
bottom-quartile model on **30 of 30 paths** (BQR 100%; Wilson 95% CI
88.6–100%), with Kendall τ = **−0.50** and selected-model bias
**+0.218 IC** (mean across-model bias +0.063). Purged k-fold, CPCV, and
walk-forward selected a bottom-quartile model on **0 of 30 paths** (Wilson
95% CI 0–11.4%), with τ = +0.64 to +0.65 and selected-model bias +0.004 to
+0.006 IC. The `h = 5` case replicates the pattern (100% vs 0%).
With fast nuisance characteristics the naive BQR falls to **0 of 30**: the
failure is the interaction of label overlap, feature persistence, and model
capacity, not a generic property of cross-validation.

The corrected real ETF check **shows a point-rank reversal at `h = 5`, with
wide uncertainty**, and is mixed at `h = 20`. At `h = 5`, naive k-fold selected
the worst holdout model (rank 8/8; −0.003 IC; P(bottom) = 0.756), while all
honest protocols selected the best (rank 1/8; +0.026; P(top) = 0.367). At
`h = 20`, naive ranks 5/8, walk-forward and purged k-fold rank 3/8, and CPCV
ranks 7/8 (bottom quartile). The real ranking is not the synthetic ranking.
The naive development CV is mostly label-shuffle leakage at both horizons
(null 0.125 and 0.264). This is one survivor-selected sample, not a population
estimate; the technical note reports the full caveat.

## Claim / evidence table

| Claim | Evidence | Tier |
|---|---|---|
| Naive k-fold can select a bottom-quartile model when nuisance features are persistent | 30/30 paths in `h20_high` and `h5_high`; 0/30 in the fast-nuisance controls; removing the leak-prone candidate still selects the second-worst model 30/30 at a fixed 25% width (2/7) | Observed, synthetic |
| Optimism and rank reversal are distinct failures | Naive selected-model bias +0.218 IC and τ −0.50 at `h20_high`; honest protocols +0.004–0.006 IC and τ +0.64–0.65 | Observed, synthetic |
| The channel is temporal label overlap × persistence × capacity | Whole-day ablation 30/30; fast control 0/30; naive CV gap +0.088 → +0.229 as GBM capacity rises (depth and leaf size vary together) | Observed / derived, synthetic |
| The naive CV score is entirely leakage on the stress path | Zero-signal null mean 0.220 (p95 0.233) vs 0.218 in the synthetic signal case, for the same leak-prone model | Observed, synthetic |
| BQR is a tail metric, not a top-half guarantee | h20 bottom-half selection: WF 3.3%, purged 6.7%, CPCV 10.0%; all have BQR 0% | Observed, synthetic |
| The BQR result is stable across truth draws | 2,000 truth resamples: naive 100% [100,100]; honest 0% [0,0]; selection-path Wilson intervals 88.6–100 / 0–11.4; this is not a joint confidence interval | Observed, synthetic |
| Purge/embargo sizing | 16-cell grid: BQR 0 everywhere; leaky-model optimism 0.0048 → 0.0009 at `(20,20)`, paired +0.0039 [0.0020, 0.0057]; selected bias flat; curve not monotone; decision rule not supported | Observed, synthetic |
| Real ETF external check | `h=5`: naive rank 8/8, all honest 1/8; `h=20`: naive 5/8, walk-forward/purged 3/8, CPCV 7/8 (bottom quartile); label-shuffle null 0.125/0.264 | Observed, real single sample; h5 supports, h20 mixed |

## Reproduction

Tested on Windows with Python 3.10.0. The exact versions used for the committed
results are in `requirements-lock.txt`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# POSIX:   source .venv/bin/activate

# exact tested environment (recommended for exact reproduction)
pip install -r requirements-lock.txt
pip install -e . --no-deps
# or, for a compatible fresh environment:
# pip install -e ".[dev,docs]"

python -m playwright install chromium   # only needed to rebuild the one-pager
python -m pytest -q

# real panel: not committed; downloads the Yahoo Finance snapshot
python scripts/fetch_data.py

# confirmatory synthetic run (30 seeds × 4 regimes) and independent truth
python scripts/run_truth.py --seeds 60 --start 9000 --n-jobs 4
python scripts/run_synthetic.py --seeds 30 --start 1000 --n-jobs 4

# diagnostics
python scripts/run_sensitivity.py --regime h20_high --seeds 20 --n-jobs 4
python scripts/run_sensitivity.py --regime h5_high --seeds 20 --n-jobs 4
python scripts/run_null.py --regime h20_high --seeds 10 --n-jobs 4
python scripts/run_null.py --regime h5_high --seeds 10 --n-jobs 4
python scripts/run_injections.py --seeds 20 --n-jobs 4
python scripts/run_injections.py --seeds 10 --start 2000 --null --n-jobs 4
python scripts/run_capacity.py --seeds 5 --start 1100

# real track (checkpointed per null shuffle; rerun to resume)
python scripts/run_real.py --horizon 20 --null-shuffles 20
python scripts/run_real.py --horizon 5 --null-shuffles 20

# tables and figures
python scripts/analyze_main.py --protocols naive_kfold,naive_day_kfold,walk_forward,walk_forward_purged,purged_kfold,cpcv
python scripts/analyze_sensitivity.py --regime h20_high
python scripts/analyze_sensitivity.py --regime h5_high
python scripts/analyze_null.py
python scripts/analyze_injections.py
python scripts/analyze_real.py
python scripts/analyze_ties.py
python scripts/analyze_robustness.py
python scripts/make_figures.py
python scripts/make_tables.py
python scripts/make_claims.py
python scripts/verify_results.py

# rendered one-pager (US Legal 8.5 x 13 in, one page)
python summary/build_one_pager.py
python scripts/audit_one_pager.py
```

`run_real.py` writes each completed null shuffle to `null.json`; rerunning the
same command resumes from the checkpoint. `--reuse-dev` reuses a completed
`dev_cv.json` instead of recomputing stage 1.

### What is reproducible

- **Synthetic track:** exact from the integer seeds and frozen config. A fresh
  regeneration of selection seed 1000 and truth seed 9000 was compared
  field-by-field with the committed JSON and matched, excluding the runtime
  field. Protocol code, generator, truth, and seeds are frozen in
  `configs/main.json`.
- **Analyses:** `analyze_*.py` rebuild the summary JSON, tables, and figures from
  the committed seed files; `verify_results.py` checks the config/source hashes,
  seed counts, raw-summary consistency, and real holdout means.
- **Real track:** the raw Yahoo Finance files are not redistributed. The manifest
  records their SHA256; `fetch_data.py` re-downloads the current history, which
  may differ. Exact real-data reproduction requires the same snapshot;
  `real_summary.json` records both hashes (close
  `b89b0fbca6b06e93d368624c30f0b786b3221bc0f769c87399ad1a6cdfa5c83d` and the
  volume hash).
  The real result is a single-sample external check, not a population estimate.
- **One-pager:** the committed PDF/PNG are the reference artifacts. Rebuilding
  requires Chromium via Playwright and the Google Fonts named in the template;
  the PDF embeds the fonts.

## Documents

- `docs/00_preregistration.md` — frozen design, hypotheses, seeds, decision rule.
- `docs/01_methods.md` — purge geometry, CPCV combinatorics, estimands.
- `docs/02_technical_note.md` — results and interpretation.
- `docs/03_one_pager.md` — text fallback for the designed one-pager.
- `docs/04_analysis_notes.md` — deviations, embargo correction, shared-seed and
  tie disclosures.
- `docs/05_validation_report.md` — claim audit, verification record, and
  reproducibility scope.
- `docs/06_decision_reliability.md` — research framing, decision metrics,
  model-risk checklist, and boundaries.
- `notebook/protocol_benchmark.ipynb` - executable stress-test exhibit.
- `summary/one_pager.pdf` / `.png` / `.html` — designed 8.5 × 13 in portrait
  one-pager (requested as US Legal / Long Bond; 8.5 × 13 in is Long Bond/Folio),
  one page (text fallback: `docs/03_one_pager.md`).

## Repository layout

- `src/cvlab/` — generator, protocols, models, metrics, and real-data loader.
- `scripts/` — run, analyze, freeze, and verify entry points.
- `configs/main.json` — frozen design and source hashes.
- `results/` — committed seed outputs, aggregates, tables, and figures; layout in
  `results/README.md`.
- `notebook/` - executed stress-test exhibit.
- `summary/` — designed one-pager (PDF/PNG/HTML), chart source, and build script.
- `docs/` — pre-registration, methods, technical note, analysis notes.

## Related work

Overlapping-label leakage and purging/embargo/CPCV are established (López de
Prado 2018; Kaufman et al. 2012; Kapoor & Narayanan 2023). Blocked and
time-series CV are established (Roberts et al. 2017; Bergmeir et al. 2018).
Selection bias under multiple trials is established (Bailey & López de Prado
2014). This project's contribution is the decision-level stress test and the
negative sizing result, not a new splitter. Full citations are in
`docs/02_technical_note.md` §1.1 and `docs/06_decision_reliability.md`.

## License and data

Code and text are released under the MIT License (`LICENSE`). The Yahoo Finance
price/volume snapshot is not redistributed: `data/raw/manifest.json` records the
source and SHA256, and `scripts/fetch_data.py` re-downloads it subject to
Yahoo's terms. Third-party data remains subject to its own terms.

## Limitations

The synthetic DGP is a mechanism test, not a calibrated market simulator. Its
slow nuisance features are pure noise and asset-identifying, so the synthetic
leak is a stress-test upper bound. The real track is one survivor-selected ETF
sample with a noisy holdout. IC is a statistical target, not a net-of-cost P&L.
See the pre-registration §11 for the full list.
