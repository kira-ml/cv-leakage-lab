# Results layout

- `synthetic/main/` — 120 confirmatory selection paths: 30 seeds × 4 regimes.
- `synthetic/truth/` — 60 truth seeds × 4 regimes. The same 60 seeds are reused
  across regimes; these are not 240 independent paths.
- `synthetic/sensitivity/` — purge/embargo grid (`h20_high`, `h5_high`).
- `synthetic/null/` — zero-signal calibration (`h20_high`, `h5_high`).
- `synthetic/injections/` — preprocessing leak injections.
- `synthetic/capacity/` — GBM capacity dose-response check (depth and leaf size vary together).
- `real/h20/`, `real/h5/` — corrected real ETF runs, including development CV,
  null calibration, injections, and the untouched holdout.
- `summary/` — aggregates, tables, figures, and claim JSON built from the above.
- `pilot/`, `pilot_truth/` — disclosed pilot seeds; not confirmatory evidence.

The pre-fix outputs from the embargo correction are not part of this release.
The correction and its disposition are documented in
`docs/04_analysis_notes.md` §6.
