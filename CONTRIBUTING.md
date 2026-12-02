# Contributing

Issues and reproducibility reports are welcome. For a bug or a failed
reproduction, include:

- the command you ran;
- Python and package versions (or `requirements-lock.txt`);
- the seed, regime, and config hash;
- the full traceback or the conflicting number.

Do not commit `data/raw/` or credentials. The real track downloads Yahoo
Finance data through `scripts/fetch_data.py`; the manifest records the snapshot
hash. Changes to the frozen experiment modules require a new config/source hash
and a disclosure in the technical note.
