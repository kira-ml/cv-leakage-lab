# Data

## Real track

- **Source:** Yahoo Finance via `yfinance`, downloaded 2026-12-01.
- **Files:** `raw/etf_close.parquet` (adjusted close) and `raw/etf_volume.parquet`.
- **Universe:** 30 currently listed US ETFs spanning US equity, international
  equity, sectors, bonds, commodities, and the dollar. The fixed list is in
  `src/cvlab/realdata.py`.
- **Adjustment:** `auto_adjust=True`; close is total-return adjusted. Volume is
  split-adjusted but not dividend-adjusted.
- **Survivorship:** the universe is currently listed. ETFs that closed or were
  delisted are absent. This is disclosed and not corrected.
- **Timeline:** raw 2007-01-03 to 2024-12-31; development 2009-01 to 2021-12;
  holdout 2022-01 to 2024-12. The development window ends `h` days before the
  holdout, so no development label uses a holdout return.
- **Integrity:** `raw/manifest.json` records the download timestamp, tickers,
  row count, and SHA256 of both parquet files. The real summary records both the
  close and volume hashes in `data_manifest`.

The raw files are not committed. Regenerate with:

```bash
python scripts/fetch_data.py
```

If Yahoo Finance changes history, the hash in the manifest changes. The
committed results record the hash used for the run.

## Synthetic track

No external data. The generator is `src/cvlab/generator.py`; every path is
reproducible from its integer seed and the frozen config in
`configs/main.json`.
