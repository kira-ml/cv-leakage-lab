# Decision Reliability for Financial ML

This note states the project's research focus and its boundary. The object of
study is not cross-validation as a score estimator. It is the **reliability of a
validation protocol as a model-selection decision instrument**.

## 1. The decision

A validation lead or model-risk reviewer must decide whether a protocol is
reliable enough to select the model that goes forward. The relevant failure is
not only "the CV score is too high." It is "the protocol selects a model that is
materially worse out of sample." The two can diverge: a protocol can be biased
upward and preserve the ranking, or have modest average bias and invert it.

The decision is:

> Given a candidate zoo, a label horizon, and a validation geometry, does the
> protocol select a model outside the acceptable tail often enough to reject the
> protocol for this decision?

## 2. Estimand and metric hierarchy

The primary estimand is the **bottom-quartile selection rate (BQR)**: the
probability that the selected model falls in the true bottom quartile of the
candidate ranking. The truth is the mean holdout IC over 60 independent paths,
disjoint from the 30 selection paths; the same seeds are reused across regimes.

BQR is deliberately a **tail metric**. It answers a model-risk question, not a
ranking-correlation question. It is paired with:

| Metric | Decision question |
|---|---|
| BQR | How often does the protocol select a genuinely bad model? |
| Bottom-half rate | How often does it select a below-median model? |
| Worst-model rate (point) | How often does it select the single worst model? The bottom two are close, so this is a point-rank metric. |
| Selected-model bias | How optimistic is the score of the model actually chosen? |
| Mean bias | Is the protocol biased on average across the zoo? |
| Regret | What IC is lost relative to the true best model? |
| Kendall tau | Does the protocol preserve the ordering? |
| Truth-draw stability | Is the tail result stable across truth resamples? This is not a joint confidence interval. |

No single metric is sufficient. BQR can be zero while an honest protocol still
selects rank 5–6 in a minority of paths; mean bias can be modest while the
selected-model bias is large. The project reports the hierarchy so a reviewer
can see which decision failure is being measured.

## 3. What is established, and what this project adds

**Established.** Overlapping labels create dependence across observations;
shuffled CV leaks; purging, embargo, and combinatorial purged CV are standard
responses. Blocked and time-series CV are established. These are not the
project's claims.

**Added by this project.**

1. A controlled, independent-truth **stress test** that measures the selection
   decision, not just score inflation.
2. A quantitative separation of **mean bias** from **selected-model bias**, with
   BQR, bottom-half, point worst-model, regret, and truth-draw stability
   reported together.
3. A **negative sizing result**: once blocks are contiguous, BQR is flat at zero
   and the `h`-sized purge/embargo rule is not identified as necessary. The grid
   does show the leaky model's optimism falling at `(20, 20)`, but that is a
   level effect; BQR cannot distinguish sizing cells because the baseline is
   already zero. Contiguous geometry removes the decision failure in this
   design; the common sizing prescription is not established as necessary.
4. Evidence that **zero-signal null calibration detects absolute inflation, not
   rank reversal**. The leaky h20 score (0.218) is at the null mean and below the
   null p95 (0.233), yet the model is selected 30/30.
5. A real single-sample check showing `h = 5` / `h = 20` asymmetry; it is an
   external consistency check, not a population estimate.
6. A reproducible harness: generator, splitters, null calibration, ETF panel,
   committed seeds/results, 29 tests, and clean-clone CI.

## 4. Evidence in one table

| Regime | Protocol | BQR | Bottom-half | Worst (point) | Selected bias | Tau |
|---|---|---:|---:|---:|---:|---:|
| h20 persistent | Naive k-fold | 100% | 100% | 100% | +0.218 | −0.50 |
| h20 persistent | Walk-forward | 0% | 3.3% | 0% | +0.005 | +0.64 |
| h20 persistent | Purged k-fold | 0% | 6.7% | 0% | +0.006 | +0.64 |
| h20 persistent | CPCV | 0% | 10.0% | 0% | +0.006 | +0.65 |
| h5 persistent | Naive k-fold | 100% | 100% | 100% | +0.128 | −0.41 |
| h5 persistent | all honest | 0% | 0% | 0% | +0.0001…+0.0003 | +0.80…+0.82 |

The h20 honest protocols never select the bottom quartile, but their bottom-half
rates are not zero. BQR is a tail guarantee, not a guarantee that every
selection is top-half. At 30 paths these rates are imprecise; the Wilson
intervals are in `results/summary/tables/main.md`. The truth-draw stability
check is 100% for naive k-fold and 0% for each honest protocol at both horizons;
it is a stability check, not a joint confidence interval.

## 5. Model-risk use

A validation review can use the stress test as a template:

1. **State the decision and the unacceptable tail.** "Bottom quartile" is a
   policy choice; make it explicit and test adjacent thresholds.
2. **Use independent truth.** A protocol cannot be judged against its own
   holdout if that holdout is reused or selected.
3. **Report the decision metrics together.** BQR, bottom-half, point
   worst-model, selected bias, regret, and rank stability.
4. **Bootstrap the truth as well as the selection paths.** A 100% BQR from a
   finite truth sample needs a truth-uncertainty check.
5. **Calibrate on a zero-signal null, but do not treat it as a rank-reversal
   detector.** It detects absolute inflation.
6. **Count holdout uses.** A reused holdout is an external check, not a pristine
   confirmatory test.
7. **Separate geometry from sizing.** Contiguous blocks are the first-order
   control; the exact purge/embargo length may not be identified.

## 6. Boundaries

- The synthetic DGP is a stress test, not a market simulator; its failure rate
  is an upper bound, not a base rate.
- The 100% BQR is one leak-prone candidate's selection frequency in a designed
  zoo, not a zoo-wide failure probability.
- The real ETF sample is survivor-selected and one path; the holdout was
  evaluated before and after the embargo correction, so it is a reused external
  check, not a pristine confirmatory test. The h5 point-rank reversal has wide
  uncertainty (P(bottom) = 0.756; P(top) = 0.367), and h20 is mixed with CPCV in
  the bottom quartile.
- IC is not net-of-cost P&L. The project does not claim a trading strategy.
- The full 120-seed pipeline was not rerun end-to-end during the final
  validation; two seeds, the summary rebuild, the clean-clone checks, and CI
  were verified.

## 7. Related work

- López de Prado, M. (2018). *Advances in Financial Machine Learning*, ch. 7.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data
  mining: Formulation, detection, and avoidance. *ACM TKDD*, 6(4).
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in
  machine-learning-based science. *Patterns*, 4(9).
- Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio.
  *Journal of Portfolio Management*, 40(5).
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with
  temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*,
  40(8).
- Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). A note on the validity of
  cross-validation for evaluating autoregressive time series prediction.
  *Computational Statistics & Data Analysis*, 120.

## 8. What would change the conclusion

- An independent real sample with a stable protocol ranking, rather than one
  survivor-selected path.
- A DGP in which the leak-prone candidate is not bottom-quartile, which would
  make the 100% BQR a zoo artifact rather than a mechanism result.
- A protocol with zero BQR but materially high bottom-half or point worst-model
  rates, which would show that BQR alone is insufficient.
- A monotone sizing curve with an identified `h`, which would reverse the
  negative sizing result.
- A model zoo in which the naive selection is not concentrated in one candidate,
  which would change the candidate-specific caveat.
