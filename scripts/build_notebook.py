"""Build the executable protocol benchmark notebook."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "protocol_benchmark.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md(
        """
# Decision Reliability for Financial ML

### Overlapping labels, inverted rankings

**Question.** When labels overlap, how much optimism does each validation
protocol induce, and how often does the protocol select a model that is
genuinely in the bottom quartile?

**Decision.** Whether to accept a CV-selected model for deployment, and how to
size purge and embargo relative to the label horizon `h`.

This notebook reads committed results. The experiments are reproduced by the
scripts in `scripts/`; the notebook is the exhibit, not a re-run.
"""
    ),
    code(
        """
from pathlib import Path
import json
from IPython.display import Markdown, Image, display

ROOT = Path.cwd()
if not (ROOT / "results").exists():
    ROOT = ROOT.parent
SUMMARY = ROOT / "results" / "summary"
FIG = ROOT / "figures"

def show_table(name):
    path = SUMMARY / "tables" / f"{name}.md"
    if path.exists():
        display(Markdown(path.read_text(encoding="utf-8")))
    else:
        print(f"missing table: {path}")

def show_fig(name, width=900):
    path = FIG / name
    if path.exists():
        display(Image(filename=str(path), width=width))
    else:
        print(f"missing figure: {path}")

def load(name):
    path = SUMMARY / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
"""
    ),
    md(
        """
## 1. What is measured

The primary metric is the **bottom-quartile selection rate (BQR)**: the
fraction of paths on which the model selected by a protocol is in the true
bottom quartile of the eight candidates. With eight models, the bottom quartile
is ranks 7–8.

The truth is the mean holdout IC over **60 independent paths**, disjoint from
the **30 selection paths**. This avoids the winner's-curse channel in which the
selected model's own holdout contributes to the ranking it is judged against.

Secondary metrics: selected-model optimism (`CV - true IC`), Kendall tau
between the CV ranking and the true ranking, and regret in IC units.
"""
    ),
    code(
        "main = load('main_summary.json')\nprint('regimes:', list(main['regimes']) if main else 'missing')"
    ),
    md("## 2. Headline: rank reversal by protocol"),
    code("show_fig('fig01_rank_reversal.png')"),
    md(
        """
Read the two columns separately. The **persistent-nuisance** column is the
stress case; the **fast-nuisance** column is the negative control. A protocol
that is reliable should be near zero in both. The dashed line is 0.25, the rate
of a uniformly random choice among eight models.
"""
    ),
    code("show_table('main')"),
    md("## 3. The truth ranking"),
    code("show_fig('fig04_truth_ranking.png')\nshow_table('truth')"),
    md(
        """
The truth is estimated from independent paths, so the intervals are sampling
intervals over paths, not confidence intervals for a single backtest. Adjacent
models whose intervals overlap should not be treated as cleanly ordered.
"""
    ),
    md("## 4. Optimism, not just rank reversal"),
    code("show_fig('fig03_leaky_bias.png')"),
    md(
        """
The leak-prone model is `gbm_deep_slow`: high-capacity trees on persistent
nuisance characteristics. Its CV score can be far above its true IC under the
naive split, while the purged and temporal protocols keep the gap small.
"""
    ),
    md("## 5. Mechanism checks"),
    code(
        """
cap = ROOT / 'results' / 'synthetic' / 'capacity' / 'summary.json'
if cap.exists():
    show_table('capacity')
    print(json.dumps(json.loads(cap.read_text()), indent=2))
else:
    print('capacity check not run')
"""
    ),
    md(
        """
The capacity check is exploratory: it varies the depth of the slow-feature GBM.
If the leak is memorisation, the naive CV gap should increase with capacity
while the holdout stays near zero. The ablation `naive_day_kfold` (whole days
shuffled, no purge) separates temporal leakage from same-day cross-sectional
leakage; the results table reports both.
"""
    ),
    md("## 6. Purge and embargo sizing"),
    code("show_fig('fig05_purge_embargo_heatmap.png')"),
    code(
        """
sens = load('sensitivity_h20_high.json')
if sens:
    print(json.dumps(sens.get('decision_rule'), indent=2))
    show_table('sensitivity_h20_high')
else:
    print('sensitivity summary missing')
"""
    ),
    md(
        """
The green box marks `purge = h`, `embargo = h`. The decision rule was frozen
before the run: the `(h, h)` cell must be within 5 percentage points of the
grid minimum and at least 50% below `(0, 0)`. If it is not, the empirical curve
replaces a universal rule.
"""
    ),
    md("## 7. The leakage floor and injected leaks"),
    code("show_fig('fig06_null_floor.png')\nshow_table('null')"),
    code("show_fig('fig07_injected_leaks.png')\nshow_table('injections')"),
    md(
        """
The zero-signal null preserves the feature and overlap structure but removes
the signal. A protocol whose null CV IC is materially above zero is reporting
leakage, not prediction. The injections test whether common pipeline leaks are
detectable: full-sample scaling is expected to be benign; full-sample feature
screening is expected to inflate CV and show up as a CV-holdout gap.
"""
    ),
    md("## 8. Real-data external check"),
    code(
        "show_fig('fig08_real_holdout.png')\nshow_table('real')\nshow_table('real_models')"
    ),
    md(
        """
The real track is one survivor-selected ETF sample. The holdout is the only
arbiter available, and it is itself uncertain: the table reports block-bootstrap
rank intervals and the probability that each protocol's selection is in the
holdout bottom quartile. At `h = 5` the holdout replicates the reversal (naive
selects the worst model; all honest protocols the best); at `h = 20` it is mixed
and noisy. A holdout that cannot separate models is reported as underpowered,
not as confirmation.
"""
    ),
    md(
        """
## 9. What survives

- The synthetic contrast is a **mechanism demonstration**, not a universal
  failure rate. The slow nuisance features are deliberately pure noise and
  asset-identifying, so the stress case is an upper bound.
- The negative control (fast nuisance) and the capacity dose-response are the
  evidence that the effect is memorisation, not a generic "CV is bad" claim.
- The real track is a single sample; it can illustrate, not establish, a
  population ranking.
- The recommendation is conditional: purge at least `h`, embargo at least `h`,
  and calibrate the protocol on a zero-signal null. If the sensitivity grid
  rejects the rule, use the empirical curve.

## 10. Reproduction

```bash
pip install -e ".[dev,docs]"
python -m pytest -q
python scripts/fetch_data.py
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
python scripts/make_figures.py
python scripts/make_tables.py
python scripts/make_claims.py
python scripts/verify_results.py
```
"""
    ),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {"name": "python", "version": "3.10"}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(OUT))
print(f"wrote {OUT}")
