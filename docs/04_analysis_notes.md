# Analysis notes and deviations

## 1. Wilson intervals for binary rates

The pre-registration (§8) specified percentile bootstrap intervals over paths
for rates and means. The bootstrap is correct for means and for rates away from
the boundary. At a boundary it is degenerate: with 30/30 successes, every
resample has 30/30, so the percentile interval is `[1, 1]`; with 0/30 it is
`[0, 0]`. That is not a useful uncertainty statement.

The committed summary keeps the pre-registered bootstrap. The report and the
generated tables add **Wilson score intervals** for binary rates (BQR and
worst-model rate). The point estimates are identical. The Wilson interval is a
reporting correction for a known boundary defect, not a change to the estimand,
the seeds, the design, or the decision rule.

Example: 30/30 gives a Wilson 95% interval of approximately `[0.886, 1.000]`;
0/30 gives `[0.000, 0.114]`.

## 2. Zero-baseline decision rule

The pre-registered sizing rule requires the `(h, h)` cell to be at least 50%
below `(0, 0)` in BQR. If BQR at `(0, 0)` is zero, that relative reduction is
undefined. The analysis treats the rule as **not supported** in that case and
reports a flat grid. It does not call zero-vs-zero a successful reduction. This
edge case is reported rather than hidden; it is exactly what the contiguous
blocked grid produces.

## 3. Regret intervals

Regret is computed against the population truth, which is fixed across
selection paths. When every path selects the same model, the path-level regret
is constant and its bootstrap interval is degenerate. The report gives the
point regret and the worst case, and treats truth uncertainty separately via
the truth bootstrap where relevant. It does not present a degenerate bootstrap
interval as if it were sampling uncertainty.

## 4. Frozen code

The frozen experiment modules are listed in `configs/main.json`. The Wilson
helper lives in `src/cvlab/intervals.py` and is used only by the reporting
layer; it is not part of the frozen experiment pipeline. `scripts/make_tables.py`
and `scripts/make_claims.py` are reporting code.

## 6. Post-run embargo correction (2026-12-02)

The original `embargo_days` removed training days `[b+1, b+e]` after a
contiguous test run `[a,b]`. For `e <= h-1` that window is a subset of the
purge `[a+1-h, b+h-1]`, so the embargo axis was partly inert and the duplicate
cells were bit-identical. This was a real implementation defect, not a
presentation choice.

The corrected embargo removes `[b+h, b+h+e)` — the next `e` training days
after the test label window — and is additive to the purge. The protocol unit
test now checks that the embargo removes ten days after a twenty-day purge, and
that the cells are not duplicates.

Affected and rerun on the **same seeds** (no design or seed change):

- `purged_kfold`, `cpcv`, and `walk_forward_purged` in all 120 selection paths.
- The 16-cell `h20_high` purge/embargo grid and the `h5_high` grid.
- The real development-sample CVs at `h = 20` and `h = 5`.

Unaffected: naive k-fold, the whole-day ablation, plain walk-forward, the
independent truth (holdout fits), and the generator. The reported results use
the corrected runs. The frozen design hash is unchanged; the source hash is
updated.

## 7. Shared seeds across regimes

The four regimes are built on the same 30 selection and 60 truth seeds; the
generator's returns do not depend on the horizon or on the nuisance-feature
persistence, and only the labels and the last five features change. The
per-regime Wilson intervals (30 paths) and truth intervals (60 paths) are valid.
The aggregate counts are **regime-path evaluations**, not 120/240 independent
paths. The report says "four regimes built on the same 30 selection and 60 truth
seeds" and does not claim 240 independent paths.

## 8. Near-duplicate truth models

The truth's ranks 2–4 are three all-feature ridge models with a spread of
0.0001 against a truth SE of 0.0014. They are statistically tied. The report
states this and adds a tie-robust rank check: Kendall tau on a six-model subset
with the duplicate ridges removed, and on the full zoo with truth ICs rounded to
three decimals. The BQR is unaffected because the bottom quartile is separated
from the rest.

## 9. Corrected results at a glance (2026-12-02)

- **Main:** naive 30/30, honest 0/30 at both horizons. `h20` honest tau
  +0.64…+0.65 and bias +0.0047…+0.0057; `h5` honest tau +0.80…+0.82 and bias
  +0.0001…+0.0003. The naive rows are unchanged from the pre-fix run.
- **Sensitivity:** `h20` BQR 0/20 in every cell. Leaky-model optimism
  +0.0048 -> +0.0009 at `(20,20)`, paired +0.0039 [0.0020, 0.0057]; selected
  bias flat; curve not monotone (`(40,40)` +0.0024); decision rule not
  supported. `h5` BQR 0/7; leaky optimism negative (-0.003…-0.005) in every
  cell.
- **Null:** `h20` naive 0.220 mean / 0.233 p95; purged 0.016 p95; `h5` naive
  0.131 / 0.139; honest 0.006.
- **Tie-robust tau:** naive -0.45…-0.48; honest +0.67…+0.68. Not a tie artifact.
- **Leave-one-model-out:** strict BQR 0/30 without `gbm_deep_slow` (width
  1/7), but fixed-25% BQR 30/30 (width 2/7); naive still selects
  `gbm_deep_all` (truth rank 6/7) 30/30. The strict 0% is a denominator
  artifact.
- **Real:** corrected rerun complete. `h = 5`: naive rank 8/8, all three honest
  protocols rank 1/8; `h = 20`: naive 5/8, walk-forward/purged 3/8, CPCV 7/8
  (bottom quartile). Label-shuffle nulls: naive 0.125/0.264; honest
  0.024–0.032 (`h5`) and 0.061–0.074 (`h20`). One survivor-selected sample.

## 10. Release-validation corrections (2026-12-02)

An independent red-team review of the release candidate produced these
corrections. None changes the experiment outputs; they change labels, scope,
and presentation.

- **Average-bias lead.** The page no longer says the naive protocol is
  "unbiased on average." Its mean across-model bias is +0.063 IC; the
  selected-model bias is +0.218 IC. The lead now says "modest average bias."
- **Selected-model label.** "Optimism +0.22" is relabeled "selected-model bias
  +0.22 (mean +0.06)" to distinguish it from the mean optimism defined in the
  pre-registration.
- **Real h20 CPCV.** The one-pager now states that CPCV selected rank 7/8
  (bottom quartile) at `h = 20`, alongside naive 5/8 and walk-forward/purged
  3/8. The real ranking is not the synthetic ranking.
- **Leave-one-model-out width.** The strict 0/30 changes the bottom-quartile
  width from 2/8 to 1/7. The fixed-25% width (2/7) gives 30/30; both are now
  reported. The one-pager's "second-worst 30/30" wording is unchanged.
- **Purge/embargo rule.** The page no longer presents `purge = embargo = h` as
  a supported sizing rule. It is a conservative default; the BQR grid is flat
  and the exact size is not identified.
- **Null-floor scope.** The page now says the null detects absolute inflation,
  not rank reversal, and must be paired with the BQR check. The leaky h20 CV
  (0.218) is at the null mean and below the p95 (0.233).
- **Capacity wording.** "GBM depth" is corrected to "GBM capacity" because the
  dose-response varies depth and leaf size together.
- **Source hash coverage.** The frozen source hash now covers all 12 experiment
  modules, including `extras.py`, `realdata.py`, `intervals.py`, and
  `plotting.py`. The design/config hash is unchanged.
- **Test pin.** `pytest` is bounded to `<9.2` because 9.2.0 crashes on Python
  3.10 before collection; the tested pin is 9.1.1.

## 11. Decision-reliability audit (2026-12-03)

The publication was postponed for a decision-reliability review. The following
changes are positioning and disclosure, not new experiment results.

- **Specialization framing.** The project is now explicitly a decision-level
  stress test of validation-protocol reliability, not a new splitter. The
  technical note, README, and one-pager state that overlapping-label leakage and
  purging/embargo/CPCV are established.
- **Truth uncertainty.** The truth-draw stability check is reported: 100% naive
  and 0% honest across 2,000 truth resamples, with selection-path Wilson
  intervals 88.6–100% and 0–11.4%. This is not a joint confidence interval.
- **Threshold sensitivity.** BQR is a tail metric. At h20 the honest protocols'
  bottom-half selection rates are 3.3% (walk-forward), 6.7% (purged k-fold), and
  10.0% (CPCV), even though their BQR is 0%.
- **Null-floor scope.** The 10-path p95 is an order statistic near the sample
  maximum; it is described as a descriptive floor, not a precise quantile.
- **Holdout reuse.** The real holdout was evaluated in the pre-fix and corrected
  runs. The correction was chosen from the code/method audit, not the holdout,
  but the holdout is disclosed as reused.
- **Positioning and related work.** The note now cites López de Prado (2018),
  Kaufman et al. (2012), Kapoor & Narayanan (2023), Bailey & López de Prado
  (2014), Roberts et al. (2017), and Bergmeir et al. (2018).
- **Publication state.** The repository was made private during the review; the
  public tag is not visible until a new release decision.
