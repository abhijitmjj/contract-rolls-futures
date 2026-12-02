# Contract Rolls Change the Persistence Benchmark for Commodity Futures Forecasts

Public-data replication repository for **Abhijit Gupta**, *Contract Rolls Change the Persistence Benchmark for Commodity Futures Forecasts* (November 2026).

The compiled manuscript is at **[`paper/main.pdf`](paper/main.pdf)** (8 pages; LaTeX source in [`paper/main.tex`](paper/main.tex)), and a ready-to-upload arXiv source archive is bundled at [`paper/arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz).

---

## Summary

Using publicly archived, contract-identified daily futures quotes across 17 commodity markets in 2021--2023 (`pysystemtrade` multiple-price CSVs, 2004--2019 training, 2020 validation):

- **Active quote vs. fixed origin contract:** A pooled term-structure ridge regression reduces geometric mean RMSE by **+1.59%** (95% block interval `[1.10, 2.07]%`) over a validation-selected price-only benchmark across 35,579 active-quote windows. On the 34,300 shared windows where both targets are marked, the active-quote gain is **+0.96%** while the fixed-contract gain collapses to **-0.05%** (`[-0.16, +0.06]%`) — a paired target difference of **1.01 percentage points** (`[0.47, 1.57]`).
- **Mechanical roll controls:** Gains reside entirely in roll-switch windows (**+5.36%** vs. **-0.52%** on unchanged windows), and a zero-parameter ex-ante roll rule multiplying the origin forward spread by training-period switch probability reduces active-quote RMSE by **+1.89%** (`[1.16, 2.63]%`), outperforming the full fitted curve regression.

---

## Repository Structure

```text
.
├── paper/
│   ├── main.tex                    # Standalone 8-page LaTeX manuscript (with 17-market appendix)
│   ├── main.pdf                    # Compiled PDF (0 warnings/errors)
│   ├── canola_roll.pdf             # Figure 1: Canola 26 Feb--1 Mar 2021 roll case study
│   ├── target_results.pdf          # Figure 2: Active-quote vs. fixed-contract gains
│   ├── roll_controls.pdf           # Figure 3: Post hoc roll-aware controls
│   └── arxiv_submission.tar.gz     # Flat arXiv upload bundle (main.tex + 3 PDFs)
├── study/
│   ├── PROTOCOL.md                 # Pre-scoring two-target evaluation protocol
│   ├── ROLL_CONTROL_PROTOCOL.md    # Post hoc roll-control protocol
│   ├── get_data.py                 # Verifies (or fetches) 24 frozen pysystemtrade CSVs
│   ├── curve_features.py           # Causal same-contract features & maturity slopes
│   ├── curve_fit.py                # Pooled ridge curve model & price-only benchmarks
│   ├── curve_score.py              # Equal-cell geometric RMSE & paired circular-block CI
│   ├── roll_controls.py            # Zero-parameter J, b+J, jump/slope ablations & menu
│   ├── roll_diagnostic.py          # Switch attribution & common-support scores
│   ├── contract_audit.py           # Paired target-gain contrast & contract-ID audit
│   ├── roll_figures.py             # Generates all 3 vector PDF figures
│   ├── data/                       # 24 frozen gzipped raw CSVs + Git blob manifest.json
│   └── results/                    # Precomputed dated forecasts, scores & diagnostics
├── tests/
│   └── test_contract_roll.py       # Automated pytest verification suite
├── reproduce.sh                    # One-command full offline reproduction + PDF build
└── pyproject.toml                  # Python 3.13+ metadata & dependencies
```

---

## Reproducibility

Requires Python 3.13+ (`numpy`, `pandas`, `matplotlib`) and TeX Live (`pdflatex`) to rebuild the PDF.

### 1. Environment setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run automated tests

```sh
python -m pytest -v
```

### 3. Full offline reproduction

```sh
sh reproduce.sh
```

Or run individual stages inside `study/`:

```sh
cd study
python get_data.py                                        # Verify raw SHA-1/byte digests
python curve_fit.py                                       # Fit models across 17 eligible markets
python curve_score.py                                     # Score active-quote & fixed-contract targets
python roll_controls.py                                   # Evaluate zero-parameter J & controls
python roll_diagnostic.py                                 # Switch/unchanged attribution
python contract_audit.py --study . --out results          # Paired target contrast & contract audit
python roll_figures.py --study . --out ../paper           # Regenerate Figures 1--3
cd ../paper && pdflatex main && pdflatex main             # Recompile paper/main.pdf
```

---

## License

- **Code (`study/`, `tests/`, `reproduce.sh`):** Released under the [MIT License](LICENSE).
- **Manuscript and figures (`paper/`):** Copyright © 2026 Abhijit Gupta. All rights reserved. Preprint distributed under the arXiv.org perpetual, non-exclusive license; journal versions subject to publisher terms.
- **Third-party raw data (`study/data/`):** Frozen snapshots from the public [`pysystemtrade`](https://github.com/pst-group/pysystemtrade) multiple-price archive (commit `bbf5cf823e16be1cca27493a94099eb8cf33f6e7`), subject to upstream terms.
