# Validation report

**Date:** 2026-12-03
**Repository:** https://github.com/kira-ml/cv-leakage-lab (private during review)
**Artifacts:** `summary/one_pager.pdf` (612 × 936 pt, one page),
`results/summary/*.json`, `notebook/protocol_benchmark.ipynb`.
**Status:** private review copy; publication postponed pending this
decision-reliability audit. No release tag is present; a fresh tag will be
created only after the owner approves a public release.

## 1. Claim audit

| # | Claim on the one-pager | Evidence | Tier | Result |
|---|---|---|---|---|
| 1 | Naive `k`-fold selected a bottom-quartile model 30/30 at `h = 20` | `main_summary.json`, `h20_high/naive_kfold` BQR 1.00 [0.886, 1.00] | Observed, synthetic | PASS |
| 2 | Purged, CPCV, walk-forward selected 0/30 | same, BQR 0.00 [0.00, 0.114] each | Observed, synthetic | PASS |
| 3 | Kendall τ = −0.50 | `h20_high/naive_kfold` τ = −0.5024 [−0.533, −0.469] | Observed, synthetic | PASS |
| 4 | Selected-model bias +0.22 IC (mean +0.06) | selected bias +0.2176 [0.2145, 0.2205]; mean bias +0.0630 | Observed, synthetic | PASS |
| 5 | Honest τ ≈ +0.65; selected-model bias +0.004…+0.006 | τ 0.6405–0.6452; bias 0.0047–0.0057 | Observed, synthetic | PASS |
| 6 | Same pattern at `h = 5` | naive 30/30; honest 0/30; τ 0.80–0.82 | Observed, synthetic | PASS |
| 7 | Fast-nuisance control 0/30 | `h20_low`, `h5_low` BQR 0/30 | Observed, synthetic | PASS |
| 8 | Whole-day shuffle reproduces the leak (100%) | `naive_day_kfold` 30/30, τ −0.45 | Observed, synthetic | PASS |
| 9 | Naive CV gap +0.09 → +0.23 with GBM capacity; holdout ≈0 | capacity table +0.088, +0.168, +0.229; holdout −0.010, −0.011, −0.008 | Observed, synthetic | PASS |
| 10 | Contiguous blocked split leaks 0.005 at `purge = 0`, 0.001 at `purge = h`; no BQR | sensitivity `(0,0)` +0.0048, `(20,20)` +0.0009; BQR 0/20 | Observed, synthetic | PASS |
| 11 | BQR grid flat; null floor 0.233 vs 0.016 | sensitivity 0/20 every cell; null p95 0.233 vs 0.016 | Observed, synthetic | PASS |
| 12 | 60 truth seeds and 30 selection seeds, shared across four regimes | seed files: 30/60 per regime; same seed ranges | Design fact | PASS |
| 13 | Real `h = 5`: naive rank 8/8 (P bottom 0.756); honest 1/8 (P top 0.367) | `real_summary.json`, holdout ranks | Observed, real single sample | PASS |
| 14 | Real `h = 20`: naive 5/8; walk-forward/purged 3/8; CPCV 7/8 (bottom quartile) | same | Observed, real single sample | PASS |
| 15 | 30 ETFs, 4,006–4,021 days depending on horizon, 10 features, 2022–2024 holdout | `dev_cv.json` meta; panel shape; 30 columns | Data fact | PASS |
| 16 | 29 tests; frozen config; pre-registered design | `pytest`; `verify_results.py`; pre-registration | Verified | PASS |
| 17 | BQR is stable across truth draws | 2,000 truth resamples: 100% naive, 0% honest; selection-path Wilson 88.6–100 / 0–11.4; not a joint CI | Observed, synthetic | PASS |
| 18 | Zero BQR is a tail result, not a top-half guarantee | h20 bottom-half: WF 3.3%, purged 6.7%, CPCV 10.0%; BQR 0% | Observed, synthetic | PASS |
| 19 | The real holdout is reused, not pristine | pre-fix and corrected evaluations; correction chosen from code audit | Design fact / disclosed | PASS |
| 20 | The project is a decision-level stress test, not a new splitter | standard purging/embargo/CPCV; contribution is BQR + negative sizing + null-scope evidence | Positioning | PASS |

The page does **not** claim a market base rate, net-of-cost P&L, a new splitter,
a universal sizing rule, or that the real model ranking matches the synthetic
one. It now also states that BQR is a tail metric and does not certify every
selection.

### Red-team corrections applied

- The lead no longer calls the naive protocol "unbiased on average"; its mean
  bias is +0.063 IC and its selected-model bias is +0.218 IC.
- "Optimism +0.22" is labeled **selected-model bias**, distinct from mean
  optimism.
- The real `h = 20` sentence now says CPCV selected rank 7/8 (bottom quartile),
  not merely "honest 3–7/8"; the page also states that the real ranking is not
  the synthetic ranking.
- The leave-one-model-out check reports both the strict width (1/7, 0/30) and a
  fixed 25% width (2/7, 30/30); the strict 0% is a denominator artifact.
- The purge/embargo recommendation is a conservative default, not a supported
  sizing rule.
- The null-floor rule is scoped to absolute inflation and paired with the BQR
  check; the leaky h20 CV (0.218) is below the null p95 (0.233).
- "GBM depth" is corrected to "GBM capacity" because depth and leaf size vary
  together.
- The source hash now covers all 12 experiment modules, including `extras.py`,
  `realdata.py`, `intervals.py`, and `plotting.py`, and normalizes CRLF to LF.
  `.gitattributes` enforces LF; a clean GitHub clone passes the hash check.
- The previous “0.22 IC under zero signal and picks the worst model 30/30”
  sentence was split: the 0.22 is the zero-signal null; the 30/30 is the
  signal-case BQR, and the robust claim is bottom-quartile membership, not
  rank 8.
- The one-pager now says “GBM capacity” where depth and leaf size vary together.
- The README offers the exact `requirements-lock.txt` install path before the
  compatible-range install.
- BQR is now explicitly a **tail metric**; h20 honest bottom-half rates are
  3.3–10.0% even though BQR is 0%.
- The contribution is a **controlled stress test**, not a reliability benchmark:
  the 30/30 is one deliberately planted leak-prone candidate in a designed zoo,
  not a zoo-wide reliability estimate.
- The **worst-model** rank-8 claim is downgraded. The bottom two truth ICs are
  separated by less than one marginal SE; the robust claim is bottom-quartile
  membership. The point worst-model rate is reported, not used as primary.
- The **truth-draw stability** check is reported as a stability check, not a
  joint confidence interval; the selection-path Wilson intervals remain separate.
- The **h5 null comparison** now uses the real h5 null (0.1249, p95 0.1390), not
  the synthetic null; the real CV is 0.037 above the mean and 0.023 above p95.
- The **sizing** claim now says the `h`-sized rule is not identified as
  necessary, not that sizing is insufficient; the grid shows a level effect at
  `(20,20)` but BQR is already zero at `(0,0)`.
- The real holdout is disclosed as reused after the embargo correction, not a
  pristine confirmatory test.

### Positioning: what is established and what this adds

**Established:** overlapping labels create dependence; shuffled CV leaks;
purging, embargo, and CPCV are standard; blocked/time-series CV and selection
bias are established (López de Prado 2018; Kaufman et al. 2012; Kapoor &
Narayanan 2023; Bailey & López de Prado 2014; Roberts et al. 2017; Bergmeir et
al. 2018).

**Added:** a decision-level stress test with independent truth; BQR plus
bottom-half/point-worst/selected-bias/regret/τ; a truth-draw stability check; a
negative sizing result; evidence that null calibration detects absolute
inflation, not rank reversal; a real h5/h20 check; a reproducible harness.

The project does not claim a new splitter, a new leakage mechanism, a market
base rate, or a P&L result. The practical contribution is a model-risk review
template: state the unacceptable tail, use independent truth, report decision
tail metrics together, bootstrap the truth, calibrate the null, count holdout
uses, and separate geometry from sizing.

## 2. Verification record

| Check | Command | Result |
|---|---|---|
| Unit tests | `python -m pytest -q` | 29 passed |
| Frozen hashes | `python scripts/verify_results.py` | config `5e7959…`; source `2ca424…` (12 modules, LF-normalized) |
| Clean-venv install + tests | fresh venv, `pip install -e ".[dev,docs]"`, `pytest` | 29 passed (pytest 9.1.1; 9.2.0 is excluded because it crashes on Python 3.10) |
| GitHub Actions | `.github/workflows/tests.yml` | success on code commits `9d414a9`, `840106b`, `a60179d`, `c67c678`; verifies results on every push |
| Clean GitHub clone | `git clone …`; `verify_results.py`; `pytest` | 0 failures; 29 passed |
| Source-hash line endings | CRLF-normalized hash; `.gitattributes` LF | Windows worktree and clean LF clone match |
| Truth-draw stability | `main_summary.json` `bottom_quartile_rate_truth` | 100% naive; 0% honest; not a joint CI |
| Threshold sensitivity | `main_summary.json` `bottom_half_rate`; `tables/main.md` | h20 honest 3.3–10.0%; naive 100% |
| Integrity checks | `python scripts/verify_results.py` | 0 failures |
| One-pager audit | `python scripts/audit_one_pager.py` | 0 failures |
| PDF geometry | PyMuPDF | 1 page, 612 × 936 pt, bottom margin 9.02 pt |
| Template tokens | `audit_one_pager.py` | none |
| Notebook | `nbconvert --execute` | 12/12 code cells, 0 error outputs |
| Synthetic seed reproduction | regenerate seeds 1000 (`h20`) and 1029 (`h5`); truth 9000 and 9059 | field-for-field identical, excluding `elapsed_sec` |
| Summary rebuild | `analyze_main.py` to a separate output | `main_summary.json` identical |
| Real `h = 20` | corrected additive embargo | naive 5/8; WF/purged 3/8; CPCV 7/8 |
| Real `h = 5` | corrected additive embargo | naive 8/8; all honest 1/8 |

The clean-venv check initially installed pytest 9.2.0 and failed before test
collection with `AttributeError: 'NodeId' object has no attribute '_str_cache'`.
The dev dependency is now bounded to `pytest>=8,<9.2`; the tested pin is 9.1.1.
This is recorded rather than hidden.

## 3. Reproducibility scope

- **Synthetic track:** exact from the integer seeds and frozen config; verified
  on selection seeds 1000 (`h20`) and 1029 (`h5`) and truth seeds 9000 and 9059.
  The committed seed files are the evidence base.
- **Analyses:** the main summary rebuilds identically from the committed seeds;
  `verify_results.py` checks hashes, seed counts, raw-summary consistency, and
  real holdout means.
- **Real track:** the raw Yahoo Finance snapshot is not redistributed. The
  manifest records both parquet hashes; `real_summary.json` carries them in
  `data_manifest` (close
  `b89b0fbca6b06e93d368624c30f0b786b3221bc0f769c87399ad1a6cdfa5c83d`).
  `fetch_data.py` re-downloads current history, which may differ. Exact real
  reproduction requires the same snapshot. The real result is one
  survivor-selected sample, not a population estimate.
- **One-pager:** the committed PDF/PNG are the reference artifacts. Rebuilding
  requires Chromium via Playwright and the Google Fonts named in the template;
  the PDF embeds the fonts.

## 4. Limitations that remain

- The synthetic DGP is a stress test, not a calibrated market simulator.
- The 100% BQR is one leak-prone candidate's selection frequency, not a
  zoo-wide failure rate; without it, the naive split still selects the
  second-worst model 30/30 at a fixed 25% width (2/7).
- The real ETF universe is survivor-selected and the holdout is one path. The
  holdout was evaluated in the pre-fix and corrected runs; it is a reused
  external check, not a pristine confirmatory test.
- IC is not net-of-cost P&L.
- BQR is a tail metric. At h20 the honest protocols' bottom-half rates are
  3.3–10.0% even though their BQR is 0%.
- The exact `h`-sized purge/embargo rule is not identified once blocks are
  contiguous; the sensitivity grid is flat in BQR.
- Truth ranks 2–4 are statistically tied; the tie-robust check is reported but
  does not make the middle ranks identifiable.
- The full 120-seed synthetic run was not repeated end-to-end during this
  validation; selection seeds 1000 and 1029, truth seeds 9000 and 9059, and the
  summary rebuild were reproduced exactly.

## 5. Release decision

**Provisional PASS for a private decision-reliability review; publication
remains postponed pending the independent red-team and verifier reports.** The
one-pager, technical note, positioning note, README, and notebook are consistent
with the committed results. The repository is private. A public release requires
a fresh tag after this audit and the owner's explicit decision; no claim of
real-data population reproducibility is made.
