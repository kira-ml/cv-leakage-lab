# One-page summary — text fallback

**Designed artifact:** [`summary/one_pager.pdf`](../summary/one_pager.pdf) ·
[`summary/one_pager.png`](../summary/one_pager.png) ·
[`summary/one_pager.html`](../summary/one_pager.html). US Legal / Long Bond,
8.5 × 13 in, portrait, one page (8.5 × 13 in is Long Bond/Folio; the requested
label is retained).

---

## Overlapping Labels, Inverted Rankings

A controlled stress test of how validation geometry decides which financial ML
model reaches production — measured against independent truth.

**A validation protocol can have modest average bias and still select a
bottom-quartile candidate.** Financial labels are `h`-day forward returns: at `h = 20`, adjacent
labels share 19 of 20 return days. A shuffled `k`-fold trains on most of the
test label. The distinctive failure is not score inflation alone; it is **rank
reversal**.

Across four regimes built on the same 30 selection and 60 truth seeds, the
naive split selected a bottom-quartile model in every persistent-nuisance path;
purged `k`-fold, CPCV, and walk-forward selected none. With fast nuisance
features the reversal disappears.

| Metric | Result |
|---|---|
| Naive `k`-fold picked the leak-prone candidate (`h = 20`, persistent) | **100%** (30/30; Wilson 95% CI 88.6–100%) |
| Purged, CPCV, walk-forward | **0%** (0/30; Wilson 95% CI 0–11.4%) |
| Kendall τ, naive CV vs truth | **−0.50** |
| Truth seeds | **60 total, reused across 4 regimes** (disjoint from selection) |

### The test

- 2×2 design: `h ∈ {5, 20}` × nuisance persistence `{0.20, 0.99}`.
- 8 fixed ridge/GBM candidates; 4 headline protocols; 30 selection + 60 truth
  paths per regime, with seeds shared across regimes.
- Real: 30 ETFs, 4,006 days (`h20`; 4,021 for `h5`), 10 point-in-time
  features; 2022–2024 holdout.

### What the evidence shows

1. **The ranking inverts.** In the `h = 20` stress case, naive `k`-fold selected
   a bottom-quartile model 30/30 (BQR 100%; Wilson 88.6–100%); τ = −0.50;
   selected bias +0.22 IC (mean +0.06). Purged/CPCV/walk-forward: 0/30;
   τ ≈ +0.65; bias +0.004…+0.006.
2. **It is the interaction, not CV.** With fast nuisance features the naive BQR
   falls to 0/30. Whole-day shuffling reproduces the leak (100%); the naive CV
   gap rises +0.09 → +0.23 with GBM capacity while holdout stays ≈ 0.
3. **The geometry is the lever.** Row/day shuffling leaks 0.22 IC at zero
   signal; in the signal case it picks a bottom-quartile model 30/30. A contiguous
   blocked split leaks 0.005 at `purge = 0` and 0.001 at `purge = h`, and picks
   0/20. The BQR grid is flat; the null p95 is 0.233 vs 0.016.

### The practical rule

1. **Hold out contiguous blocks.** Never shuffle rows or days.
2. **If you purge or embargo, `h` is a conservative default;** the exact size
   is not identified.
3. **Null-calibrate for absolute inflation, not rank reversal.** Pair it with
   the BQR check.
4. **Report rank stability** and keep a chronological holdout.

### What this does not establish

The synthetic DGP is a stress test, not a base rate: its slow nuisance features
are pure noise and asset-identifying, so the synthetic failure rate is an upper
bound. The 100% is the leak-prone candidate's selection frequency, not a
zoo-wide rate. The real ETF holdout is one survivor-selected sample: at
`h = 5`, naive k-fold selected a bottom-quartile model on point rank (8/8;
−0.003 IC; P(bottom) = 0.756) and all honest protocols the best (1/8; +0.026
IC; P(top) = 0.367); at `h = 20`, naive ranks 5/8, walk-forward/purged 3/8,
CPCV 7/8 (bottom quartile). The real ranking is not the synthetic ranking. One
survivor-selected path, not a population estimate. IC is not net-of-cost P&amp;L; BQR is a tail metric; adjacent models
are not always cleanly separated; the exact sizing rule is not identified.

**Why it matters.** For decision reliability and model-risk review, not just
model tuning. A protocol can be anti-correlated with truth under a common split;
the score alone hides the decision risk. The mechanism is not ETF-specific: any
`h`-step overlapping label creates the same train/test dependence.

### Design and communication

The page is a decision-reliability research note, not a project flyer: a navy
masthead states the contribution, one forest plot carries the decision-level
result, and the limitations sit beside the practical rule rather than in a
footnote. The closing colophon states what others can reuse. The text avoids
first-person claims and treats the 100% as a candidate-specific selection
frequency, not a zoo-wide failure rate.

### Open artifact

The generator, splitter suite, null-calibration harness, and ETF panel are
separable. A new protocol can be calibrated on the same zero-signal null and
compared against the 0.25 random-choice baseline. Pre-registration, frozen
config, and 29 tests make the synthetic results auditable and rebuildable; the
real panel is pinned by SHA256.

---

**Evidence:** `results/summary/main_summary.json`,
`sensitivity_h20_high.json`, `null_summary.json`, `real_summary.json`,
`docs/02_technical_note.md`, `docs/06_decision_reliability.md`,
`notebook/protocol_benchmark.ipynb`.
**Design:** pre-registered in `docs/00_preregistration.md`; frozen config
`configs/main.json`; 29 tests.
