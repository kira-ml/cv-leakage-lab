# Decision Reliability for Financial ML

### Overlapping labels, inverted rankings: a controlled stress test of validation-protocol reliability

**Working paper · mini project · 2026-12-01**
**Ken Ira Lacson Talingting**

---

## Abstract

Overlapping labels and shuffled k-fold splits leak information across folds in
financial time series. The usual diagnostic is score inflation. The
decision-relevant failure is **rank reversal**: the protocol selects a model
that is genuinely worse out of sample. This note measures both under a
controlled 2×2 design that crosses label horizon (`h = 5, 20`) with
nuisance-feature persistence (`0.20, 0.99`), using eight fixed ridge/GBM
candidates, and compares naive k-fold, walk-forward, purged + embargoed k-fold,
and CPCV. The four regimes are built on the same 30 selection and 60 truth
seeds; the truth is the mean holdout IC over the 60 truth paths, disjoint from
selection. In the persistent-nuisance stress case,
naive k-fold selected the leak-prone `gbm_deep_slow` in **100% of paths**
(Wilson 95% CI 88.6–100%), and that model is bottom-quartile against
independent truth; purged k-fold and CPCV never selected a bottom-quartile
model (**0%**; 0–11.4%). The
effect disappears when the nuisance features are fast, is reproduced by
shuffling whole days without purging, and increases monotonically with model
capacity. A 30-ETF external check is reported with a block-bootstrapped
holdout. The result is a decision-level stress test: contiguous test blocks are
the first-order control; once blocks are contiguous, the purge/embargo grid is
flat and the exact `h`-sized sizing rule is not identified as necessary. It is
not a universal failure rate, a new splitter, a reliability benchmark, or a P&L
estimate.

---

## 1. The decision problem

Cross-validation is usually discussed as an estimator of a score. In model
selection it is a **decision instrument**: it ranks candidates and the winner
is deployed. A protocol can be unbiased for the level of a score and still
reverse the ordering of two close models; it can also be biased upward and
still preserve the ordering. The two failures have different costs, and only
the second changes the model that reaches production.

Financial labels make the first failure easy. An `h`-day forward return

```
y_t = sum_{j=1..h} r_{t+j}
```

shares `h - 1` return days with `y_{t+1}`. For stationary returns with no serial
correlation,

```
Corr(y_t, y_{t+1}) = (h - 1) / h.
```

At `h = 20` that is 0.95. A random split that puts day `t` in train and day
`t+1` in test is not a mild approximation: it trains on 95% of the test label.
If the features are persistent, a flexible model can learn the shared path and
the CV score rises while the deployable signal does not.

This project separates three questions:

1. **Optimism**: how much does the CV score overstate true out-of-sample IC?
2. **Rank reversal**: how often does the protocol select a model in the true
   bottom quartile?
3. **Sizing**: how large must purge and embargo be, relative to `h`, to remove
   the damage?

The primary estimand is the bottom-quartile selection rate (BQR). It is
deliberately not "did the protocol pick the single best model": picking the
second-best model is not a decision failure, while picking a bottom-quartile
model is.

### 1.1 What this note does and does not contribute

The leakage mechanism is established: overlapping labels create dependence, and
purging, embargo, and CPCV are the standard responses (López de Prado 2018;
Kaufman et al. 2012; Kapoor & Narayanan 2023). This note does **not** propose a
new splitter or a new leakage mechanism.

It contributes a decision-level stress test and diagnostic:

1. **BQR** as the selection estimand, with Wilson intervals and a
   truth-draw stability check.
2. A controlled design with independent truth, so score optimism and selection
   error are measured separately.
3. A **negative sizing result**: once blocks are contiguous, BQR is flat and
   the `h`-sized purge/embargo rule is not identified.
4. Evidence that zero-signal **null calibration detects absolute inflation, not
   rank reversal**.
5. A real single-sample check with `h = 5` / `h = 20` asymmetry.
6. A reproducible harness: seeds, splitters, null calibration, ETF panel, 29
   tests, and clean-clone CI.

The intended reader is a model-risk reviewer or validation lead deciding
whether a protocol is reliable enough to select a model. The note is not a
claim that purged CV is new, that the synthetic failure rate is a market base
rate, or that IC is P&L.

**Related work.** López de Prado (2018, *Advances in Financial Machine
Learning*, ch. 7) develops purging, embargo, and combinatorial purged CV.
Kaufman et al. (2012, *ACM TKDD* 6(4)) formalize leakage in data mining.
Kapoor & Narayanan (2023, *Patterns* 4(9)) document leakage-driven
reproducibility failures across fields. Bailey & López de Prado (2014,
*Journal of Portfolio Management* 40(5)) quantify selection bias under
multiple trials. Blocked and time-series CV are established in Roberts et al.
(2017, *Ecography* 40(8)) and Bergmeir et al. (2018, *Computational Statistics
& Data Analysis* 120).

## 2. Design

### 2.1 Synthetic data-generating process

A panel of `N = 80` assets and `T = 3000` days. Each asset has `K = 10`
characteristics following independent AR(1) processes:

- 3 **fast signal** characteristics with persistence `(0.2, 0.4, 0.6)`; only
  these enter the conditional mean.
- 2 fast nuisance characteristics with persistence `0.2`.
- 5 **slow nuisance** characteristics with persistence `rho_nuisance`.

Returns are

```
r_{i,t+1} = alpha_{i,t} + beta_i' f_{t+1} + sigma_{i,t} eps_{i,t+1} + u_{i,t+1}
alpha_{i,t} = signal_scale * sum_k w_k x_{i,t,k}   (k in the 3 signal features)
```

with three common factors, stochastic volatility (`rho = 0.95`), and a slow
idiosyncratic AR(1) component (`rho = 0.95`, weight `0.15`) that the candidate
models do not observe. The slow component creates serial dependence beyond the
label-overlap window; without it, embargo length would be untestable by
construction.

The 2×2 design is:

| Regime | h | Nuisance persistence | Purpose |
|---|---:|---:|---|
| `h20_high` | 20 | 0.99 | Leak-prone stress case |
| `h20_low` | 20 | 0.20 | Negative control: same horizon, no persistence |
| `h5_high` | 5 | 0.99 | Does the horizon scale the damage? |
| `h5_low` | 5 | 0.20 | Control |

The persistence manipulation changes only the five slow nuisance
characteristics. It does not change the signal, the horizon, the models, or the
protocols. Each regime is run on 30 independent paths. The truth uses 60
further independent paths.

### 2.2 Candidate models

Eight fixed candidates, no tuning inside any protocol:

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
model family; the real track uses the same families on actual ETF
characteristics.

### 2.3 Protocols

| Name | Split | Purge | Embargo | Role |
|---|---|---|---|---|
| `naive_kfold` | 5 folds, shuffled (asset, day) rows | none | none | Canonical leaky baseline |
| `walk_forward` | 5 expanding blocks, 40% initial train | none | none | Common temporal baseline |
| `purged_kfold` | 5 contiguous day blocks | `h` | `h` | Purged + embargoed k-fold |
| `cpcv` | 6 groups, 2 test groups (15 splits) | `h` | `h` | Combinatorial purged CV |
| `naive_day_kfold` | 5 folds, shuffled whole days | none | none | Mechanism ablation |
| `walk_forward_purged` | as walk-forward | `h` | `h` | Boundary-leak ablation |

A training label at `t` covers `[t+1, t+h]`; a test label at `s` covers
`[s+1, s+h]`. They overlap iff `t + h >= s + 1` and `t + 1 <= s + h`. For a
contiguous test run `[a, b]`, the exact purge set is

```
t in [a + 1 - h, b + h - 1].
```

The implementation uses the union of contiguous test runs, not a fixed-width
buffer. `purged_kfold` uses contiguous test blocks: if test days were scattered
uniformly with `h = 20`, every training day would be within 20 days of a test
day and purging would delete almost the entire training set. The comparison
would measure data starvation, not leakage. Train fractions are reported for
every protocol.

CPCV uses `G = 6` contiguous groups and `k = 2` test groups: 15 splits, each day
tested 5 times. The score averages the out-of-fold predictions over the five
paths and then takes the mean daily cross-sectional IC.

### 2.4 The score

For predictions `p_{i,t}` and labels `y_{i,t}`, the daily cross-sectional
Spearman correlation is computed across assets and averaged over days:

```
IC_t = corr_rank(p_{.,t}, y_{.,t})
IC   = mean_t IC_t.
```

Spearman is scale-free: a model is rewarded for ordering, not for the variance
of its forecasts. The same function is used for CV scores, holdout scores, and
the truth. Days with fewer than 10 finite assets are dropped.

Protocols are scored on the common evaluation window tested by walk-forward:
the last 60% of the development window. This prevents walk-forward from being
compared on a different period. The development window ends `h` days before the
holdout starts, so no development label uses a holdout return.

### 2.5 Truth and independence

The truth is **not** the same-path holdout. For 60 independent paths:

1. Simulate a fresh path.
2. Fit every candidate on that path's development window.
3. Score it on that path's holdout.
4. Average each model's holdout IC over the 60 paths.

This estimates the expected holdout IC of a model trained on a development
window from this generator. It removes the winner's-curse channel in which a
model's own selected path contributes to the ranking it is judged against. The
truth bootstrap resamples the 60 paths 2,000 times; the BQR is reported under
both the point ranking and the truth bootstrap (5th–95th percentile).

### 2.6 Estimands and uncertainty

Let `theta_m` be the truth IC and `m_hat(p)` the protocol's argmax.

| Estimand | Definition |
|---|---|
| Optimism bias | `CV_{p,m} - theta_m` |
| Selected-model bias | `CV_{p,m_hat} - theta_{m_hat}` |
| Rank agreement | Kendall tau between `{CV_{p,m}}` and `{theta_m}` |
| Bottom-quartile rate | `P(rank_theta(m_hat) > M - floor(M/4))` |
| Worst-model rate | `P(m_hat = argmin_m theta_m)` |
| Regret | `theta_{m_hat} - max_m theta_m` |

With `M = 8`, the bottom quartile is ranks 7–8. Confidence intervals are
percentile bootstraps over selection paths (10,000 draws). Protocol contrasts
are paired by path. No p-values are reported; the design has four regimes and
the primary contrast is pre-specified.

At a boundary a percentile bootstrap is degenerate (30/30 gives `[1, 1]`), so
the report uses Wilson score intervals for binary rates and keeps the
pre-registered bootstrap in the committed summary. This is a reporting
correction, documented in `docs/04_analysis_notes.md`; the point estimates and
the decision rule are unchanged.

### 2.7 Real track

Thirty liquid US ETFs spanning equity, sector, bond, commodity, and currency
exposures; Yahoo Finance adjusted close and volume; development 2009-01 to
2021-12; holdout 2022-01 to 2024-12. Ten point-in-time characteristics:
1/5/20/60/120/250-day momentum, 20/60-day volatility, volume shock, and 60-day
beta. Features are cross-sectionally z-scored each day; labels are `h`-day
forward returns, cross-sectionally demeaned. The same eight model families and
four headline protocols are applied at `h in {5, 20}`.

The holdout is the only arbiter available on real data, and it is itself
uncertain. Its ranking is block-bootstrapped (20-day blocks, 2,000 draws) and
reported with rank intervals, the probability that each protocol's selection is
in the holdout bottom quartile, and the probability that the holdout's top model
is stable. The real track is a single-sample external check; it cannot establish
a population ranking.

## 3. Results

### 3.1 The `h = 5` stress case

At `h = 5`, adjacent labels share four of five return days; for iid returns the
adjacent correlation is 0.80. With persistent nuisance characteristics, the
naive row k-fold selected `gbm_deep_slow` on **30 of 30 paths** (BQR 100%,
Wilson 95% CI 88.6–100%). Its CV ranking was **negatively** correlated with the
truth (Kendall tau −0.41, 95% CI −0.44 to −0.38): the leak did not merely
inflate a score, it inverted the ordering. The selected model's CV score
overstated its true IC by **+0.128** (95% CI +0.126 to +0.129), and the regret
relative to the true best was **−0.067 IC** — essentially the entire signal.

The temporal and purged protocols did not select a bottom-quartile model on any
path: walk-forward 0/30, purged k-fold 0/30, CPCV 0/30 (Wilson 95% CI 0–11.4%
for each). Their rank agreement was +0.80 to +0.82, and their selected-model
bias was **+0.0001 to +0.0003**. The contrast is not a small shift in a score;
it is a different decision.

The 100% is the **selection frequency of `gbm_deep_slow`**, the only candidate
ever selected; every other candidate has zero selections. Removing that
candidate from the zoo removes the strict bottom-quartile failure by
construction, but the naive protocol still selects `gbm_deep_all` (truth rank
6/7) on **30/30** paths; the near-bottom selection persists. Under a fixed 25%
width (bottom two of seven), that selection is bottom-quartile on **30/30**
paths, so the strict 0/30 is a denominator artifact, not evidence that the
protocol is harmless. The 100% is therefore a strict bottom-quartile label on
one candidate, not a claim that the protocol is safe without it. The
leave-one-model-out table reports both widths.

### 3.2 The `h = 5` control

With nuisance persistence 0.20, the same naive protocol, the same horizon, and
the same model zoo produced a BQR of **0/30** (0%, Wilson 95% CI 0–11.4%), a
rank agreement of +0.77, and a selected-model bias of +0.0002. The only change
was the persistence of the five nuisance characteristics. The reversal
disappears. This negative control rules out the interpretation that the result
is a generic property of cross-validation or an artefact of the model zoo.

### 3.3 The `h = 20` stress case and control

At `h = 20`, adjacent labels share 19 of 20 return days; the iid adjacent
correlation is 0.95. The naive row k-fold selected `gbm_deep_slow` on **30 of 30
paths** (BQR 100%, Wilson 95% CI 88.6–100%). Its ranking was again
anti-correlated with the truth (Kendall tau −0.50, 95% CI −0.53 to −0.47), the
selected-model bias was **+0.218 IC** (mean across-model bias +0.063), and the
regret was **−0.0315 IC**.
The whole-day ablation is indistinguishable (30/30, tau −0.45), so the channel
is temporal overlap, not the same-day cross-section.

The honest protocols selected a bottom-quartile model on **0 of 30 paths**
(Wilson 95% CI 0–11.4%). Their rank agreement was +0.64 to +0.65 and their
selected-model bias **+0.004 to +0.006 IC**, larger than at `h = 5` because the
top of the truth ranking is closer and the protocols occasionally select rank
5–6. They never select rank 7–8. The fast-nuisance control is 0/30 for every
protocol; the naive rank agreement rises to +0.71.

The truth-draw stability check (2,000 resamples of the 60 truth paths, with the
selection paths fixed) gives BQR **100%** for naive and **0%** for each honest
protocol in every draw. This is a stability check on the truth ranking, not a
joint confidence interval; the selection-path Wilson intervals remain
88.6–100% and 0–11.4%.

BQR is a **tail metric**. At `h = 20` the honest protocols' bottom-half
selection rates are 3.3% (walk-forward), 6.7% (purged k-fold), and 10.0%
(CPCV); their bottom-quartile rates are all zero. Zero BQR therefore does not
certify that every honest selection is top-half. This is why the note reports
the selected-rank histogram and rank stability alongside BQR. At 30 paths these
rates are imprecise; `results/summary/tables/main.md` reports the Wilson
intervals (roughly 1–26% for the non-zero bottom-half rates).

The worst-model rate is a **point-rank** metric. The bottom two truth ICs are
separated by less than one marginal standard error, so the robust claim is
bottom-quartile membership, not rank 8. The report keeps the point rate but does
not use it as the primary evidence.

The truth ranking at `h = 20` is: `ridge_fast_a1` 0.0317 (rank 1), the three
all-feature ridges 0.0253–0.0254 (ranks 2–4), `gbm_shallow_all` 0.0140,
`gbm_deep_all` 0.0094, `ridge_slow_a1e4` 0.0021, `gbm_deep_slow` 0.0002. The
ranks 2–4 spread (0.0001) is far inside the truth standard error (0.0014):
ranks 2–4 are not identified. The bottom quartile (ranks 7–8) is separated from
the rest and is the object of the BQR. This tie is why rank agreement is not 1.0
even for the honest protocols; it is not evidence of a failed protocol.

### 3.4 Mechanism: temporal overlap, persistence, and capacity

Three checks identify the channel.

**Blocking whole days does not help.** `naive_day_kfold` shuffles complete days
rather than individual `(asset, day)` rows, removing any same-day
cross-sectional leakage. In the `h = 5` stress case it selected the same
bottom-quartile model on 30/30 paths (BQR 100%, tau −0.41), almost identically
to the row-wise split. The leak is temporal label overlap interacting with
persistent features, not a same-day asset cross-section.

**Capacity is dose-responsive.** An exploratory check varies the depth/leaf
capacity of the slow-feature GBM (`h = 20`, persistence 0.99, five paths):

| Depth / leaf | Naive CV | Purged CV | Holdout IC | Naive gap | Purged gap |
|---|---|---|---|---|---|
| 2 / 100 | +0.078 | +0.004 | -0.010 | +0.088 | +0.014 |
| 4 / 50 | +0.156 | +0.000 | -0.011 | +0.168 | +0.012 |
| 8 / 20 | +0.221 | -0.000 | -0.008 | +0.229 | +0.008 |

The naive gap rises monotonically with capacity while the holdout stays near
zero. A model that cannot memorise the path cannot produce the leak; the
purged protocol is flat across the same variants.

**Persistence is the switch.** Sections 3.1–3.3 vary only the persistence of
the five nuisance characteristics. The low-persistence controls are near zero;
the high-persistence cases are not. This is the interaction the mechanism
predicts.

### 3.5 The purge/embargo grid: a negative sizing result

The pre-registered 16-cell grid (`purge`, `embargo` in {0, 10, 20, 40}) is flat
in the decision metric: BQR is 0 in every cell (0/20). The leak-prone model's CV
optimism falls from **+0.0048 IC** at `(0, 0)` to **+0.0009 IC** at `(20, 20)`;
the paired same-seed difference is **+0.0039 IC [0.0020, 0.0057]**. The
embargo-alone cell `(0, 20)` is +0.0031 (paired +0.0017 [0.0003, 0.0031]). The
curve is **not monotone**: `(40, 40)` is +0.0024, with a paired interval that
includes zero. The selected-model bias is flat at +0.0066–0.0067 through
`(20, 20)` and +0.0078 at `(40, 40)`; its paired differences include zero. The
pre-registered BQR decision rule is **not supported**: the `(0, 0)` baseline is
already zero, so there is no failure to reduce.

This is a substantive result, not a null one. In the signal case the row-wise
shuffle (naive k-fold) leaks 0.218 IC and selects a bottom-quartile model 30/30; the
whole-day shuffle does the same; the contiguous blocked split leaks 0.005 IC at
`purge = 0` and selects no bottom-quartile model even there. With 20 seeds per
cell, the Wilson upper bound for a 0/20 cell is about 16%; "picks none" is a
point estimate, not proof of zero risk. The binding constraint is **fold
geometry**. Purge and embargo are second-order guards: they lower the leaky
model's level at `purge = h`, but the selected-model bias does not move and the
grid is not monotone. A practitioner who keeps the row/day shuffle cannot be
rescued by purge length; one who fixes the geometry is already protected. The
exact `h`-sized sizing rule is not identified.

At `h = 5`, the 7-cell grid is also flat in BQR; the leaky model's optimism is
**negative** in every cell (−0.003 to −0.005), so the contiguous blocked split
has no residual inflation to remove at this horizon. The geometry is already
sufficient; the sizing question is second-order there as well.

### 3.6 The leakage floor and injected leaks

**Zero-signal null.** Ten independent paths with `signal_scale = 0` preserve
the features, the label overlap, and the slow component but remove the signal.
Under the row-wise naive split, the leak-prone model's CV IC has **mean 0.220
and 95th percentile 0.233**; the fast model is at 0.000. Under purged k-fold,
CPCV, and walk-forward the leak-prone model is centered at zero with 95th
percentiles of 0.016, 0.017, and 0.022. The naive CV score in the h20 signal
case is 0.218 — at the null mean. The leaky model's apparent skill under the
naive split is **entirely leakage**.

At `h = 5` the **synthetic** null floor is **0.131** (p95 0.139); the honest
floors are about 0.006. The **real** h5 label-shuffle null is **0.1249** (p95
0.1390). The h5 naive real-signal development CV is 0.162: 0.037 above the real
null mean and 0.023 above its p95. The h5 holdout is -0.003, so the increment is
not realised. The h5 case is noisier, but the synthetic naive floor is still an
order of magnitude above the honest one.

This is the practical detection rule for **absolute** inflation: a CV score
that is not above the protocol's zero-signal floor is not evidence of
prediction. The floor is protocol-specific; it must be measured, not assumed.
With ten null paths, the p95 is an order statistic close to the sample maximum;
treat it as a **descriptive floor**, not a precise 95% quantile. It is not a
rank-reversal detector. The leaky model's h20 score (0.218) is at the null mean
and below the null p95 (0.233), so the floor alone would not prevent it from
winning the eight-model selection; the BQR and rank-stability checks are what
expose the decision failure.

**Injected leaks.** The full-sample scaler is **exactly benign**: because the
features are already cross-sectionally standardized, the global affine
transform leaves the CV scores identical to the baseline. That is a useful
negative result; not every step that sounds like leakage changes a decision.

The full-sample feature screen changes the model identity. In the signal case
it often selects the true fast features, so its selected-model CV-holdout gap
is +0.0095 versus +0.0057 for the baseline, not a uniform inflation. Under zero
signal it is only mildly above the baseline (CV mean −0.0021 versus −0.0045;
p95 0.031 versus 0.027) and its holdout is negative. The preprocessing
injections are much weaker than the fold-geometry leak; the decisive diagnostic
is the null-calibrated **protocol** score, not the presence of a preprocessing
step.

### 3.7 Real ETF external check

The corrected real rerun uses the additive embargo. The naive protocol is
unaffected, as expected.

At `h = 20`, naive row k-fold selects `gbm_deep_slow` at development CV IC
**0.3085**, against a label-shuffle null of **0.2637** (p95 0.2873); the honest
protocols select at 0.0951–0.1083 against nulls of 0.0605–0.0743. On the
holdout, the naive selection scores **0.0243** (rank 5 of 8; block-bootstrap
P(bottom quartile) = 0.14). Walk-forward and purged k-fold select
`ridge_slow_a1e4` at **0.0567** (rank 3; P(bottom quartile) = 0.036), but CPCV selects
`gbm_shallow_all` at **0.0105** (rank 7; P(bottom quartile) = 0.59). The `h = 20` holdout is
noisier and does not reproduce the reversal; one honest protocol lands in the
bottom quartile. The holdout's point-top model is the bootstrap top only 34%
of the time.

At `h = 5`, naive row k-fold selects `gbm_deep_slow` at **0.1620**, against a
null of **0.1249** (p95 0.1390); all three honest protocols select
`ridge_slow_a1e4` at 0.0569–0.0611, against nulls of 0.0236–0.0317. On the
holdout, the naive selection scores **−0.0030** (rank 8 of 8; P = 0.756),
while all honest protocols select `ridge_slow_a1e4` at **+0.0263** (rank 1 of
8; P(bottom quartile) = 0.069; P(top) = 0.367). The `h = 5` path **replicates
the rank reversal on point ranks**: the shuffle picks a bottom-quartile model, the
honest splits pick the best. The holdout top model is stable only 37% of the
time.

The real slow features are not the synthetic pure-noise group.
`ridge_slow_a1e4` is the best real holdout model at `h = 5` (rank 1) and rank 3
at `h = 20`, while the synthetic best `ridge_fast_a1` is rank 8 at `h = 20`
(block-bootstrap P(bottom quartile) = 0.58). The real track supports the
**protocol-level** reversal at `h = 5`, not the synthetic **model ranking**.

The real check is therefore **consistent with the mechanism at `h = 5` and
mixed at `h = 20`**. It is a single survivor-selected sample; the `h = 5`
absolute IC is close to its null floor, and the top model is not stable. It is
not a population estimate. The synthetic design, with an independent ground
truth, carries the quantitative ranking result.

### 3.8 What the evidence supports

The controlled stress test establishes four things.

**Rank reversal is real and large when observations are shuffled across time.**
At `h = 20` with persistent nuisance characteristics, naive row k-fold selected
a bottom-quartile model against independent truth on 30/30 paths, with a CV ranking *anti-correlated*
with the truth (τ = −0.50) and selected-model bias of +0.218 IC (mean +0.063).
The whole-day shuffle is indistinguishable; the fast-nuisance control is at zero.

**The mechanism is the interaction of label overlap, feature persistence, and
model capacity.** The effect vanishes when the nuisance features are fast,
rises monotonically with GBM capacity, and is reproduced by a zero-signal null
whose naive CV IC (mean 0.220) matches the naive CV score in the synthetic
signal case (0.218). The leaky model's apparent skill is entirely leakage.

**The first-order control is fold geometry.** A contiguous blocked split
selects no bottom-quartile model even at `purge = 0`; row and day shuffling
select a bottom-quartile model on every path. Purging the label window and embargoing
the boundary reduce the residual level bias (0.0048 → 0.0009 at `purge = h`)
but do not change the decision once the geometry is fixed. The pre-registered
BQR sizing rule is therefore not supported; the report treats geometry as the
first-order control and the sizing rule as unidentified.

**The zero-signal null is a practical detector.** It gives a protocol-specific
floor. A CV score that does not exceed the floor is not evidence of prediction;
the naive floor for the leak-prone model is 0.233 (p95), the purged floor 0.016.

The real ETF check is **consistent with a point-rank reversal at `h = 5`**
(naive 8/8; all three honest protocols 1/8; P(bottom) = 0.756, P(top) = 0.367)
but is mixed at `h = 20` (naive 5/8; walk-forward and purged k-fold 3/8; CPCV
7/8, bottom quartile). The probabilities are not decisive. It is one
survivor-selected sample; the `h = 5` absolute IC is close to its null floor and
the holdout top is only 37% stable. It supports the mechanism but cannot
establish a population ranking; the synthetic design carries the quantitative
result.

None of this establishes a base rate for financial markets, a net-of-cost P&L,
or a universal `h`-sized rule. It establishes the mechanism, its direction, the
decision cost under a controlled design, and a validation geometry that removes
the failure in that design.

## 4. What survives scrutiny

### 4.1 The synthetic result is a mechanism test, not a base rate

The slow nuisance characteristics are pure noise and, at persistence 0.99,
nearly asset-identifying. A deep GBM can partition them and memorise each
asset's realised path. Real characteristics are persistent but not unique
constants, so the synthetic failure rate is an **upper bound** on the damage,
not an estimate of the base rate in financial data. The low-persistence control
and the capacity dose-response are the evidence that the mechanism is
memorisation rather than a generic "CV is bad" claim. The real track is the
external check.

The BQR is the selection frequency of **one deliberately included candidate**,
`gbm_deep_slow`; every other candidate has zero selections in the stress
regimes. Removing that candidate from the zoo removes the strict bottom-quartile
failure, but the naive protocol still selects `gbm_deep_all` (truth rank 6/7) on
30/30 paths. At a fixed 25% width (bottom two of seven), that selection is
bottom-quartile on 30/30 paths, so the strict 0/30 is a denominator artifact.
The failure is a consistent near-bottom selection, not solely one straw man; it
is still a demonstration under a designed zoo, not a zoo-wide failure
probability. The leave-one-model-out table reports both widths.

### 4.2 Optimism and rank reversal are different failures

A protocol can overstate every model's score by a constant and preserve the
ranking. The BQR is the decision metric; the optimism bias is the diagnostic.
The results report both. The naive protocol's **selected-model** bias is large
(+0.218 IC), while its mean across-model bias is +0.063 IC; the honest
protocols' selected-model bias is small but not always zero, because k-fold
still trains on future blocks. That residual is a finding, not a bug: purging
removes label overlap, not look-ahead in the training set. Walk-forward is the
causal comparator.

### 4.3 Training size is a confound, and the ablations address it

Naive k-fold trains on 80% of the development sample; walk-forward and CPCV
train on less. The naive protocol's advantage is therefore not only leakage.
The comparisons that hold training size nearly constant are:

- `naive_kfold` (0.80) versus `purged_kfold` (0.78): the primary contrast.
- `naive_kfold` (0.80) versus `naive_day_kfold` (0.80): isolates the temporal
  channel from the same-day cross-sectional channel.
- `walk_forward` (0.64) versus `walk_forward_purged` (0.63): isolates the
  boundary purge.

If the effect were only a data-size advantage, the naive and purged protocols
would rank similarly; they do not.

### 4.4 Truth uncertainty and ties

The truth is estimated, not observed. The 60-path mean has a standard error; the
truth bootstrap reports how often the bottom-quartile assignment changes. The
headline BQR is reported under both the point ranking and the truth bootstrap.
Adjacent models whose truth intervals overlap should not be treated as cleanly
ordered; the BQR label is more stable for the leak-prone model than for the
middle of the ranking.

The truth's ranks 2–4 are three near-duplicate all-feature ridges (spread
0.0001 against a truth SE of 0.0014). The report does not rely on their
ordering. Dropping the two near-duplicate ridges gives a naive tau of **−0.48**
and an honest tau of **+0.68**; rounding the truth ICs to three decimals gives
**−0.45** and **+0.67**. The naive anti-correlation and the honest agreement
survive; the continuous −0.50/+0.65 is not a tie artifact.

### 4.5 The real track is one sample, and the holdout is noisy

The ETF universe is currently listed, hence survivor-selected. The holdout is a
single path in a specific macro regime. It was evaluated in the pre-fix run and
again after the embargo correction. The correction was chosen from the code and
method audit, not from holdout results, but the holdout is no longer pristine;
treat the real check as an external consistency check, not a confirmatory test.
A CV–holdout gap on real data confounds leakage with regime shift; the real
label-shuffle null is the cleaner leakage diagnostic. The real track can
illustrate, not establish, a population ranking. If the holdout cannot separate
the models, that is reported as underpowered, not as confirmation.

### 4.6 IC is not P&L

The estimand is a statistical ranking metric, not net-of-cost performance. A
rank reversal in IC is a decision-reliability failure, but the dollar cost
depends on portfolio construction, turnover, capacity, and costs, which are out
of scope. The project does not claim a trading strategy or an alpha.

### 4.7 What the design does not identify

- Nonlinear or interactive signal would change the true ranking.
- Hyperparameter tuning inside each protocol could change both the ranking and
  the leakage; it was excluded to isolate the split.
- A delisting-inclusive stock panel would be a stronger real test than a
  survivor-selected ETF panel.
- The synthetic truth assumes stationarity across the development/holdout
  boundary. The real track is exposed to regime shift.

## 5. Recommendations

The evidence supports a **geometry-first** protocol design, with purge and
embargo as second-order guards, not as an identified sizing rule:

1. **Hold out contiguous blocks; never shuffle rows or days.** In this design
   the row-wise shuffle selected a bottom-quartile model on 30/30 paths, and the
   whole-day shuffle did the same. A contiguous blocked split did not select a
   bottom-quartile model even at `purge = 0`. Fold geometry is the first-order
   control.
2. **If you purge, `h` is a conservative default.** The exact interval is
   `[a + 1 - h, b + h - 1]` for a contiguous block `[a, b]`. Purging less than
   `h` leaves known label overlap, but the marginal decision effect on a
   contiguous split is small; do not present `h` as an identified optimum.
3. **If you embargo, test a curve around `h`.** Feature persistence can exceed
   the label horizon. On the contiguous grid the BQR is flat; the leaky model's
   CV optimism falls at `purge = h`, but the curve is not monotone and the
   selected-model bias does not move. The exact sizing rule is not identified.
4. **Calibrate on a zero-signal null for absolute inflation.** The null
   preserves the feature and overlap structure but removes the signal. It does
   not detect rank reversal; pair it with the BQR and rank-stability checks.
5. **Report decision-tail metrics, not just the winner.** BQR, bottom-half and
   point worst-model rates, Kendall tau, and the selected model's rank interval are
   more decision-relevant than a single CV score. BQR is a tail metric and does
   not certify every selection.
6. **Keep a chronological holdout, but count its uses.** Purged k-fold and CPCV
   still train on future blocks; a causal holdout checks whether the level is
   optimistic. Once the holdout has been evaluated more than once, report it as
   an external check rather than a pristine test.

The pre-registered `BQR` sizing rule is **not supported** by the contiguous
grid: the baseline cell is already at zero, so there is no failure to reduce.
The report keeps the negative result and replaces the rule with the
geometry-first recommendation. This is the project's decision-reliability
contribution: it distinguishes a protocol that is adequate on average from one
that is reliable for the selection decision, and it shows where the standard
sizing prescription stops being identified.

## 6. Reproduction

```bash
pip install -r requirements-lock.txt
pip install -e . --no-deps
python -m pytest -q

python scripts/run_truth.py --seeds 60 --start 9000 --n-jobs 4
python scripts/run_synthetic.py --seeds 30 --start 1000 --n-jobs 4
python scripts/run_sensitivity.py --regime h20_high --seeds 20 --n-jobs 4
python scripts/run_sensitivity.py --regime h5_high --seeds 20 --n-jobs 4
python scripts/run_null.py --regime h20_high --seeds 10 --n-jobs 4
python scripts/run_null.py --regime h5_high --seeds 10 --n-jobs 4
python scripts/run_injections.py --seeds 20 --n-jobs 4
python scripts/run_injections.py --seeds 10 --start 2000 --null --n-jobs 4
python scripts/run_real.py --horizon 20 --null-shuffles 20
python scripts/run_real.py --horizon 5 --null-shuffles 20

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
python summary/build_one_pager.py
python scripts/audit_one_pager.py
```

The frozen config is `configs/main.json`; the pre-registration is
`docs/00_preregistration.md`. The pilot is disclosed in the pre-registration
Appendix A. The confirmatory seeds are 1000–1029; the independent truth seeds
are 9000–9059.
