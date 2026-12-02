# Pre-registration — How much does your cross-validation lie?

**Status:** frozen before the confirmatory run.
**Date:** 2026-12-01.
**Project:** `sandbox/repos/2026-12-01-cv-leakage-lab`.
**Author:** Ken Ira Lacson Talingting.

This document fixes the question, the design, the estimands, the seeds, and the
decision rule before any confirmatory result is inspected. The pilot in
Appendix A is disclosed and is not part of the confirmatory evidence.

---

## 1. Decision this work informs

A model risk reviewer or ML lead has a development sample, a set of candidate
models, and a validation protocol. The decision is whether to accept the
protocol's selected model for deployment. The failure of interest is **rank
reversal**: the protocol selects a model that is genuinely worse than the
alternatives on untouched future data. The cost is not a cosmetic score
inflation; it is choosing the wrong model.

The secondary decision is **how to size purge and embargo** relative to the
label horizon `h`. The output is an empirical sizing curve, not a universal
constant.

## 2. Estimands

Let `M` be the number of candidate models, `theta_m` the population
out-of-sample IC of model `m` (defined in §5), and `CV_{p,m}` the score of
protocol `p` on the development sample. Let `m_hat(p)` be the protocol's
argmax.

| Estimand | Definition | Role |
|---|---|---|
| Optimism bias | `CV_{p,m} - theta_m` | How much the protocol overstates performance |
| Selected-model bias | `CV_{p,m_hat} - theta_{m_hat}` | The bias that actually enters the decision |
| Rank agreement | Kendall tau between `{CV_{p,m}}` and `{theta_m}` | Whether the ordering survives |
| Bottom-quartile rate (BQR) | `P(rank_theta(m_hat) > M - floor(M/4))` | **Primary** decision-failure metric |
| Worst-model rate | `P(m_hat = argmin_m theta_m)` | Tail failure |
| Regret | `theta_{m_hat} - max_m theta_m` | Cost in IC units |

With `M = 8`, the bottom quartile is ranks 7–8 (two models). The primary
metric is deliberately not "did the protocol pick the single best model":
selecting the second-best model is not a decision failure, while selecting a
bottom-quartile model is.

## 3. Synthetic design

### 3.1 Data-generating process

A panel of `N = 80` assets and `T = 3000` days. Each asset has `K = 10`
characteristics following independent AR(1) processes:

- 3 **fast signal** characteristics with persistence `(0.2, 0.4, 0.6)`;
  only these enter the conditional mean.
- 2 fast nuisance characteristics with persistence `0.2`.
- 5 **slow nuisance** characteristics with persistence `rho_nuisance`.

Returns are

```
r_{i,t+1} = alpha_{i,t} + beta_i' f_{t+1} + sigma_{i,t} eps_{i,t+1} + u_{i,t+1}
alpha_{i,t} = signal_scale * sum_k w_k x_{i,t,k}   (k in the 3 signal features)
```

with three common factors, stochastic volatility (`rho = 0.95`), and a slow
idiosyncratic AR(1) component (`rho = 0.95`, weight `0.15`) that the candidate
models do not observe. Labels are `h`-day forward sums:

```
y_{i,t} = sum_{j=1..h} r_{i,t+j}.
```

The slow component is included so that serial dependence exists beyond the
label-overlap window; without it, embargo length would be untestable by
construction. `signal_scale = 1e-3` gives a best-linear oracle IC of roughly
0.027 at `h = 20` and 0.055 at `h = 5`; the realized values are reported.

### 3.2 Regimes

A 2×2 design, 30 confirmatory seeds each:

| Regime | h | Nuisance persistence | Purpose |
|---|---:|---:|---|
| `h20_high` | 20 | 0.99 | Leak-prone stress case |
| `h20_low` | 20 | 0.20 | Negative control: same horizon, no persistence |
| `h5_high` | 5 | 0.99 | Does the horizon scale the damage? |
| `h5_low` | 5 | 0.20 | Control |

The persistence manipulation changes only the 5 slow nuisance characteristics.
It does not change the signal, the horizon, or the model zoo.

### 3.3 Development and holdout

The first 60% of days is the development sample; the last 40% is the holdout.
The development window ends `h` days before the holdout starts, so no
development label uses a holdout return. All protocols run inside the
development window. The holdout is used by the arbiter only.

Protocol scores are computed on the common evaluation window tested by
walk-forward: the last 60% of the development window. This prevents
walk-forward from being compared on a different period from the other
protocols.

### 3.4 Candidate models

Eight pre-registered candidates, no tuning inside any protocol:

| Model | Features | Capacity |
|---|---|---|
| `ridge_fast_a1` | 3 signal | Low |
| `ridge_all_a100` | all 10 | Low, weak regularization |
| `ridge_all_a1e4` | all 10 | Low, moderate regularization |
| `ridge_all_a1e6` | all 10 | Low, strong regularization |
| `ridge_slow_a1e4` | 5 slow nuisance | Low |
| `gbm_shallow_all` | all 10 | Medium |
| `gbm_deep_all` | all 10 | High |
| `gbm_deep_slow` | 5 slow nuisance | High, local |

The zoo deliberately contains a parsimonious model on the signal features and a
high-capacity model on persistent nuisance features. That is the contrast that
makes rank reversal testable. It is not a claim that this is the only relevant
model family.

### 3.5 Protocols

| Name | Split | Purge | Embargo | Role |
|---|---|---|---|---|
| `naive_kfold` | 5 folds, shuffled (asset, day) rows | none | none | Canonical leaky baseline |
| `walk_forward` | 5 expanding blocks, 40% initial train | none | none | Common temporal baseline |
| `purged_kfold` | 5 contiguous day blocks | `h` | `h` | Purged + embargoed k-fold |
| `cpcv` | 6 contiguous groups, 2 test groups (15 splits) | `h` | `h` | Combinatorial purged CV |
| `naive_day_kfold` | 5 folds, shuffled whole days | none | none | Mechanism ablation |
| `walk_forward_purged` | as walk-forward | `h` | `h` | Boundary-leak ablation |

Purge removes every training day whose label window intersects a test label
window. Embargo removes `e` training days after each contiguous test run.
Contiguous test blocks are used for `purged_kfold` because scattered test days
with a long `h` would purge almost the entire training set and confound
leakage with data starvation.

## 4. Truth and independence

The truth ranking is **not** the same-path holdout of the selection run. It is
computed from 60 independent draws of the same generator (seeds 9000–9059):

1. Simulate a fresh path.
2. Fit every candidate on the development window.
3. Score it on the holdout with mean daily cross-sectional rank IC.
4. Average each model's holdout IC over the 60 paths.

`theta_m` is that average. The selection seeds (1000–1029) and truth seeds
(9000–9059) are disjoint. This removes the winner's-curse channel in which a
model's own selected path contributes to the ranking it is judged against.

The truth bootstrap resamples the 60 truth paths 2,000 times. The BQR is
reported both under the point ranking and under the truth bootstrap (5th–95th
percentile). If the bottom-quartile assignment is unstable, that is reported,
not hidden.

## 5. Real track

- **Universe:** 30 liquid US ETFs spanning equity, sector, bond, commodity, and
  currency exposures (fixed list in `scripts/fetch_data.py`).
- **Data:** Yahoo Finance adjusted close and volume, downloaded 2026-12-01.
  Currently listed, therefore survivor-selected. Disclosed, not corrected.
- **Timeline:** development 2009-01 to 2021-12; holdout 2022-01 to 2024-12.
  The development window ends `h` days before the holdout.
- **Features:** 10 point-in-time characteristics (1/5/20/60/120/250-day
  momentum, 20/60-day volatility, volume shock, 60-day beta), cross-sectionally
  z-scored each day.
- **Models:** the same eight families with feature groups defined by name.
- **Protocols:** the four headline protocols, `h in {5, 20}`.
- **Arbiter:** a common final fit on the development window, then holdout IC.
  The holdout is the only arbiter available on real data, and it is itself
  uncertain. Its ranking is block-bootstrapped (20-day blocks, 2,000 draws) and
  reported with rank instability.
- **Real null:** 20 circular block shuffles of the development labels,
  preserving the h-day overlap structure. The CV IC on shuffled labels is the
  leakage floor for real features.

The real track is a single-sample external validity check. It cannot establish
a population ranking. The synthetic track carries the quantitative claims.

## 6. Hypotheses

**H1 — optimism.** In high-persistence regimes, naive k-fold has a larger
selected-model optimism bias than purged k-fold and CPCV, and the bias increases
with `h`.

**H2 — rank reversal (primary).** In `h20_high`, the naive k-fold BQR exceeds
the purged k-fold BQR. The pre-specified primary contrast is
`BQR(naive) - BQR(purged)` on the same 30 seeds, paired.

**H3 — mechanism.** `naive_day_kfold` has a BQR close to `naive_kfold` in high
persistence, so temporal label overlap dominates the cross-sectional row leak.
`walk_forward_purged` is close to `walk_forward`, so the boundary purge is a
second-order fix in this design.

**H4 — sizing.** In the purge/embargo grid, `purge = h` removes most of the
label-overlap leakage; `embargo = h` reduces residual serial-dependence
leakage; beyond `h`, the marginal reduction is small. If the data reject this,
the empirical curve replaces the rule.

**H5 — detectability.** Under zero signal, the naive k-fold CV IC is positive
while purged k-fold and CPCV are approximately zero. Full-sample feature
screening inflates CV and is detectable as a CV–holdout gap. Full-sample
scaling is expected to be benign; that is a pre-specified negative result.

## 7. Seeds, exclusions, and stopping

| Purpose | Seeds | Count |
|---|---|---:|
| Selection / main | 1000–1029 | 30 per regime |
| Independent truth | 9000–9059 | 60 per regime |
| Purge/embargo grid | 1000–1019 | 20 |
| Null calibration | 2000–2009 | 10 per null regime |
| Injected leaks | 1000–1019 | 20 |
| Pilot (disclosed) | 100–101 | 2 per regime |

No optional stopping. No seed exclusions. No confirmatory seed was inspected
before this freeze. If a bug invalidates a run, the affected runs are rerun in
full and the bug is disclosed; results are not patched seed by seed.

## 8. Analysis and uncertainty

- Percentile bootstrap over seeds (10,000 draws) for rates and means.
- Paired bootstrap for protocol contrasts on the same seeds.
- Truth bootstrap (2,000 draws over the 60 truth paths) for BQR and rank
  stability.
- Kendall tau is reported with its bootstrap CI; adjacent truth ICs are marked
  as tied when their paired truth-bootstrap difference includes zero.
- No p-values. Effect sizes with intervals. All four regimes are reported; the
  primary contrast is pre-specified and the rest are secondary/controls.
- Worst-case results are reported: the worst regime per protocol, the most
  negative regret, and the largest optimism.

## 9. Decision rule for the purge/embargo recommendation

The recommendation "purge at least `h`, embargo at least `h`" is supported only
if, in the `h20_high` grid:

1. the `(purge=h, embargo=h)` cell is within 5 percentage points of the minimum
   BQR in the 16-cell grid, and
2. it is at least 50% lower than the `(0,0)` cell.

Otherwise the report gives the empirical curve and states that a universal
`h`-tied rule is not supported by these data. The real track is not used to
tune this rule.

## 10. Falsifiers

The main claim fails if any of the following holds:

- The paired `BQR(naive) - BQR(purged)` interval in `h20_high` includes zero.
- The low-persistence control shows the same reversal, which would mean the
  effect is not persistence-driven.
- `naive_day_kfold` is materially better than `naive_kfold`, which would mean
  the cross-sectional row leak, not label overlap, drives the result.
- The truth bootstrap places the selected model outside the bottom quartile in
  more than 5% of draws, making the BQR label unstable.
- The real track's holdout cannot distinguish the models; then the real track
  is reported as underpowered, not as confirmation.

## 11. Limitations fixed before results

1. The DGP is a mechanism test, not a calibrated market simulator. The slow
   nuisance characteristics are pure noise and asset-identifying, so the
   synthetic leak magnitude is a stress-test upper bound.
2. The signal is linear and sparse. Nonlinear or interactive signal would
   change the true ranking.
3. The model zoo is fixed and small. Hyperparameter tuning could change the
   ranking; it is excluded to isolate the split.
4. IC is a statistical target, not a net-of-cost P&L. No transaction costs or
   capacity constraints are modeled.
5. The real universe is survivor-selected and ETF-based, not a delisting-
   inclusive stock panel. Its holdout is one path.
6. The synthetic truth assumes stationarity across the development/holdout
   boundary. The real track is exposed to regime shift.
7. The `purged_kfold` and CPCV still train on blocks after the test block. Any
   residual optimism from that look-ahead is a finding, not a bug; walk-forward
   is the causal comparator.

## Appendix A — Pilot disclosure

A two-seed pilot (100–101, all four regimes, all six protocols) was run after
the code passed its protocol tests and before this freeze. It showed the
intended pattern (naive BQR 100% in high-persistence regimes, 0% in
low-persistence controls; honest protocols 0%). It was used to check runtime
and to confirm the manipulation was detectable, not to estimate the
confirmatory effect. A single-seed diagnostic (100) was used earlier to
calibrate `signal_scale` and the slow-AR weight; the final values are fixed
above. Pilot numbers are not quoted as confirmatory evidence.

## Appendix B — Artifact and code freeze

- Config: `configs/main.json`.
- Config SHA256: `5e7959b76e85c06799e6cda68b4ff6e2006288a3b7022b4abe236806a36cbf43`.
- Experiment source SHA256: `47b887d69c66c219a91e7fa5c3257a85da46877bec3b4c798dd106dc47fc3f2c`.
- Modules covered: `src/cvlab/{__init__,generator,models,panel,protocols,metrics,runner,analysis,extras,realdata,intervals,plotting}.py`.
- **Post-run correction (2026-12-02):** the original embargo implementation
  removed `[b+1, b+e]`, a subset of the purge for `e <= h-1`. It was corrected
  to the additive `[b+h, b+h+e)` before reporting. The affected protocols and
  diagnostics were rerun on the same seeds; the design, seeds, hypotheses, and
  config hash are unchanged. The corrected source hash is the one above. See
  `docs/04_analysis_notes.md` §6 for the defect, scope, and rerun.
- **Source-hash scope correction (2026-12-02):** the hash was expanded from
  the eight synthetic-core modules to all twelve experiment modules, including
  `extras.py`, `realdata.py`, `intervals.py`, and `plotting.py`. This changes
  the attestation, not the experiment code or outputs. See
  `docs/04_analysis_notes.md` §10.
- **Line-ending normalization (2026-12-02):** `source_hash` now normalizes
  CRLF to LF before hashing, and `.gitattributes` enforces LF for text files.
  This makes the declared hash identical in a Windows worktree and a fresh
  Linux checkout. CI runs `verify_results.py` on every push.
