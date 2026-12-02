# Methods note — leakage geometry and estimands

This note records the derivations behind the implementation. It is not a
substitute for the pre-registration.

## 1. Overlapping labels

For daily returns `r_t` and horizon `h`,

```
y_t = sum_{j=1..h} r_{t+j}.
```

If returns are stationary with variance `sigma^2` and no serial correlation,

```
Var(y_t) = h sigma^2
Cov(y_t, y_{t+1}) = (h - 1) sigma^2
Corr(y_t, y_{t+1}) = (h - 1) / h.
```

So a 20-day label has 0.95 adjacent correlation before any feature
persistence. A random split that puts adjacent days in train and test is not a
mild approximation; it trains on 95% of the test label.

## 2. Exact purge window

A training label at day `t` covers return days `[t+1, t+h]`. A test label at
day `s` covers `[s+1, s+h]`. They overlap iff

```
t + h >= s + 1   and   t + 1 <= s + h.
```

For a contiguous test run `[a, b]`, the union of test label windows is
`[a+1, b+h]`, so the training days to remove are

```
t in [a + 1 - h, b + h - 1].
```

The implementation uses the union of contiguous test runs rather than a fixed
`h`-day buffer, so scattered folds are handled exactly. The unit tests check
this interval, not just "some rows were removed".

## 3. Embargo

Purging removes label overlap. It does not remove dependence between a test
block and training observations just outside the label window. An embargo of
`e` days removes the next `e` training days after the test label window,
`[b+h, b+h+e)` for a contiguous test run `[a,b]` with horizon `h`. It is
**additive** to the purge, not a subset of it. It is a guard against residual
serial dependence in features or returns; its required length is an empirical
question, not a theorem.

## 4. Why contiguous blocks for purged k-fold

If test days are scattered uniformly over `T` and `h` is large, every training
day is within `h` days of some test day. Purging then deletes almost the entire
training set. With `T = 2500`, 5 folds, `h = 20`, the expected gap between test
days is 5 days, so a 20-day purge window covers the timeline many times over.
The comparison would measure data starvation, not leakage. `purged_kfold`
therefore uses contiguous test blocks, which is the feasible version of
purged k-fold for long-horizon labels. The resulting train fraction is reported
for every protocol.

## 5. CPCV combinatorics

With `G` contiguous groups and `k` test groups, the number of splits is

```
C(G, k).
```

Each day belongs to one group and is a test day in `C(G-1, k-1)` splits. For
`G = 6, k = 2`, there are 15 splits and each day is tested 5 times. The primary
CPCV score averages the out-of-fold predictions over those 5 paths, then takes
the mean daily cross-sectional IC. This is a deployment-style ensemble of the
path models, not a mean of per-split ICs; the two can differ, and the choice is
fixed before the run.

## 6. Score

For predictions `p_{i,t}` and labels `y_{i,t}`, the daily cross-sectional
Spearman correlation is computed across assets, and the score is the mean over
days:

```
IC_t = corr_rank( p_{.,t}, y_{.,t} )
IC   = mean_t IC_t.
```

Spearman is used because it is scale-free: a model is not rewarded for the
variance of its forecasts, only for the ordering. Days with fewer than 10
finite assets are dropped. The same function is used for CV scores, holdout
scores, and the population truth.

## 7. Population truth

The truth is not the same-path holdout. For 60 independent paths:

1. Simulate a fresh path.
2. Fit each candidate on that path's development window.
3. Score it on that path's holdout.
4. Average each candidate's holdout IC over the 60 paths.

This estimates the expected holdout IC of a model trained on a development
window from this generator. It removes the winner's-curse channel in which a
model's own selected path contributes to the ranking it is judged against. The
truth bootstrap resamples the 60 paths; the BQR is reported under both the
point ranking and the truth bootstrap.

## 8. Bottom-quartile rate

With `M = 8` candidates, the bottom quartile is ranks 7 and 8

```
BQR_p = P( rank_theta( m_hat_p ) > M - floor(M/4) ).
```

The worst-model rate (`rank = M`) is reported alongside as a point-rank
diagnostic. It does not depend on the quartile width, but the bottom two truth
ICs may be statistically close; the primary evidence is bottom-quartile
membership, not rank 8. A protocol that picks the second-best model is not
counted as a decision failure; a protocol that picks a bottom-quartile model is.

## 9. What the synthetic experiment can and cannot identify

It identifies the **mechanism** and the **direction** of the protocol ranking
under a controlled persistence/overlap design. It does not identify a universal
failure rate for financial data. The slow nuisance characteristics are pure
noise and asset-identifying, which makes the synthetic leak an upper bound.
The real track is the external validity check, and it is a single survivor-
selected sample with a noisy arbiter.
