# Decision record

## 2026-12-03 — Postpone publication; reframe as a decision-reliability benchmark

**Decision.** Keep the repository private and postpone public release. Reframe
the project as a **Decision Reliability for Financial ML** benchmark, not a new
cross-validation method.

**Why.**

- Purging, embargo, and CPCV are established; the leakage mechanism is not new.
- The project's defensible contribution is the decision-level measurement: BQR,
  bottom-half and worst-model rates, selected-model bias, mean bias, regret,
  truth-bootstrap intervals, the negative sizing result, and the null-scope
  evidence.
- The real ETF check is one survivor-selected, reused holdout, not a population
  estimate.
- The 100% BQR is one candidate's selection frequency in a designed zoo, not a
  market base rate.

**Alternatives considered.**

- Publish the original framing as a new geometry rule: rejected as overclaiming.
- Withdraw the project: not necessary; the benchmark and diagnostic are useful
  if positioned honestly.
- Publish as a decision-reliability benchmark with explicit boundaries:
  selected.

**Release conditions.**

1. Independent red-team and verifier reports are addressed.
2. Decision-reliability framing, truth-bootstrap, bottom-half rates, null scope,
   and holdout reuse are consistent across README, note, one-pager, and notebook.
3. 29 tests, `verify_results.py`, one-pager audit, and clean-clone checks pass.
4. The repository is made public only after an explicit owner decision, with a
   fresh tag.

**Reversal.** The decision would change if an independent real sample produced a
stable protocol ranking that contradicts the synthetic result, or if the
sizing grid became monotone with an identified `h`.
