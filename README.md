# Contract Rolls Change the Persistence Benchmark for Commodity Futures Forecasts

[![arXiv](https://img.shields.io/badge/arXiv-2612.04031-b31b1b.svg)](https://arxiv.org/abs/2612.04031)
[![DOI](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2612.04031-blue.svg)](https://doi.org/10.48550/arXiv.2612.04031)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Companion Paper](https://img.shields.io/badge/Companion%20arXiv-2612.14486-b31b1b.svg)](https://arxiv.org/abs/2612.14486)

Public-data replication repository for **Abhijit Gupta**, *Contract Rolls Change the Persistence Benchmark for Commodity Futures Forecasts: Target Conventions, Model Rankings, and Economic Value* ([`arXiv:2612.04031`](https://arxiv.org/abs/2612.04031), DOI: [`10.48550/arXiv.2612.04031`](https://doi.org/10.48550/arXiv.2612.04031), `cs.CE`; cross-listed in `econ.EM`, `q-fin.ST`, `stat.AP`).

The compiled manuscript is at **[`paper/main.pdf`](paper/main.pdf)** (25 pages, 6 vector PDF figures, 8 tables, 34 peer-reviewed and primary references; LaTeX source in [`paper/main.tex`](paper/main.tex) and [`paper/references.bib`](paper/references.bib)). The self-contained arXiv v2 source upload archive is bundled at [`paper/arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz).

> **Companion paper & repository:** The separate 15-market hindsight-supervision neural forecasting study (*When Does Hindsight Supervision Help Commodity Futures Forecasting?*) is posted at **[`arXiv:2612.14486`](https://arxiv.org/abs/2612.14486)** (DOI: [`10.48550/arXiv.2612.14486`](https://doi.org/10.48550/arXiv.2612.14486)) with its self-contained code and data at [`abhijitmjj/SLFF`](https://github.com/abhijitmjj/SLFF).

---

## Summary

Using publicly archived, contract-identified daily multiple-price futures series across 17 commodity markets (`pysystemtrade` CSV extracts, 2004--2023), this study combines three exact econometric propositions with a strictly causal empirical evaluation across **8 forecasting models** (6 model families: persistence, per-market AR ridge, zero-parameter ex-ante roll rule, pooled term-structure ridge, price-only and curve-aware random Fourier kernels, and price-only and curve-aware 3-seed residual MLPs), **4 strictly causal rollover conventions** (unadjusted active quotes, fixed origin delivery contracts, causal Panama additive series, and causal ratio series), and two date-purged out-of-sample protocols (**Core 2021--2023** and **Rolling 2016--2023** across 8 annual refits):

- **Exact theory (Propositions 1--3):** Proves an exact active-quote MSE decomposition separating roll-jump alignment from roll-free price predictability, characterizes equivalence and retroactive ratio-level look-ahead leakage across the four rollover conventions, and derives the necessary and sufficient condition for strict leaderboard ranking reversal.
- **Leaderboard inversion and MCS reversal:** On unadjusted active quotes, all curve-aware models and the zero-parameter roll rule beat persistence by **+1.48% to +1.75%** in Core 2021--2023 (**+1.61% to +2.35%** in Rolling 2016--2023, winning in all 8 of 8 calendar years), pass Holm-adjusted Clark--West and HLN-DM tests (`p <= 0.0001`), and eject persistence from the 95% Hansen Model Confidence Set (`p <= 0.0004`). Switching to fixed origin contracts, causal Panama series, or causal ratio series reverses these conclusions: persistence ranks **#1** across every roll-free target, **50.0% to 57.1%** of pairwise model rankings invert (`Kendall tau in [-0.143, 0.000]`), and the roll rule plunges from #1 to #8 as the sole model eliminated from the 95% MCS.
- **Exact MSE-bias decomposition:** Holding active-quote-trained forecasts fixed, Proposition 1's identity verifies that roll-jump alignment accounts for **169.4% to 212.1%** of net active-quote $R^2_{\mathrm{OOS}}$ in Core 2021--2023 (**177.2% to 201.6%** in Rolling 2016--2023), masking negative roll-free accuracy (`-1.90%` to `-3.52%`) across every curve-aware model.
- **Tradable economic value:** In volatility-targeted 17-market portfolios over 2016--2023 (2,066 daily sessions) holding identical active-quote-trained positions, illusory active-quote paper Sharpe ratios of **2.58--3.06** collapse to **0.00--0.36** gross and **-0.22 to +0.05** net of 5 bp one-way transaction costs when evaluated on actual same-contract Panama returns. Training the same curve models cleanly on causal Panama targets cuts daily turnover by roughly threefold to fourfold and lifts net-of-5-bp Sharpe ratios across every curve family.

---

## Repository Structure

```text
.
├── paper/
│   ├── main.tex                       # 25-page flagship LaTeX manuscript (Propositions 1--3 + Appendix)
│   ├── references.bib                 # 34 verified BibTeX entries (plainnat author-year)
│   ├── main.pdf                       # Compiled PDF (0 errors, 0 warnings, 0 overfull hboxes)
│   ├── canola_roll.pdf                # Figure 1: Canola 26 Feb--1 Mar 2021 roll event
│   ├── convention_leaderboard.pdf     # Figure 2: Multi-convention RMSE gains, MCS & rank inversion
│   ├── target_results.pdf             # Figure 3: Pre-specified two-target paired comparison
│   ├── mse_bias_decomposition.pdf     # Figure 4: Exact Proposition 1 MSE-bias decomposition
│   ├── roll_controls.pdf              # Figure 5: Post hoc roll-aware controls & ablations
│   ├── rolling_stability.pdf          # Figure 6: 2016--2023 stability & paper vs. tradable Sharpe
│   └── arxiv_submission.tar.gz        # Verified arXiv v2 upload bundle (main.tex + main.bbl + .bib + 6 PDFs)
├── study/
│   ├── PROTOCOL.md                    # Pre-scoring two-target evaluation protocol
│   ├── ROLL_CONTROL_PROTOCOL.md       # Post hoc roll-control protocol
│   ├── get_data.py                    # Verifies (or fetches) 24 frozen pysystemtrade CSVs
│   ├── curve_features.py              # Causal same-contract features & maturity slopes
│   ├── curve_fit.py                   # Original pooled ridge curve model & price-only benchmarks
│   ├── curve_score.py                 # Equal-cell geometric RMSE & paired circular-block CI
│   ├── roll_controls.py               # Zero-parameter J, b+J, jump/slope ablations & 5-way menu
│   ├── roll_diagnostic.py             # Switch attribution & common-support scores
│   ├── contract_audit.py              # Paired target-gain contrast & contract-ID audit
│   ├── panel_econometrics.py          # Circular block bootstrap, CW, HLN-DM, Hansen MCS & rank audit
│   ├── benchmark_distortion.py        # 8-model x 4-convention Core 2021--2023 & Rolling 2016--2023 study
│   ├── roll_figures.py                # Generates Figures 1, 3, and 5
│   ├── distortion_figures.py          # Generates Figures 2, 4, and 6
│   ├── data/                          # 24 frozen gzipped raw CSVs + Git blob manifest.json
│   └── results/                       # Precomputed forecasts, scores, diagnostics & benchmark_distortion/
├── submission/                        # Journal cover letters, highlights, arXiv v2 notes & checklist
├── tests/
│   ├── test_contract_roll.py          # Core archive integrity, reproduction & figure checks (4 tests)
│   └── test_benchmark_distortion.py   # MLP gradient, causality, Prop 1--2 identities & PDF checks (5 tests)
├── reproduce.sh                       # One-command offline reproduction pipeline
└── pyproject.toml                     # Python 3.13+ metadata & dependencies
```

---

## Reproducibility

Requires Python 3.13+ (`numpy`, `pandas`, `scipy`, `matplotlib`) and TeX Live (`pdflatex`, `bibtex`) to rebuild the manuscript PDF.

### 1. Environment setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run automated tests (9/9 passing)

```sh
python -m pytest -v
```

### 3. Full offline reproduction

```sh
sh reproduce.sh
```

To rebuild `paper/main.pdf` with full `natbib` / BibTeX resolution directly:

```sh
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

## Citation

GitHub's **"Cite this repository"** button reads [`CITATION.cff`](CITATION.cff). To cite the paper directly in BibTeX:

```bibtex
@misc{gupta2026rolls,
  author        = {Gupta, Abhijit},
  title         = {Contract Rolls Change the Persistence Benchmark for Commodity Futures Forecasts: Target Conventions, Model Rankings, and Economic Value},
  year          = {2026},
  month         = dec,
  eprint        = {2612.04031},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CE},
  doi           = {10.48550/arXiv.2612.04031},
  url           = {https://arxiv.org/abs/2612.04031}
}
```

---

## License

- **Code (`study/`, `tests/`, `reproduce.sh`):** Released under the [MIT License](LICENSE).
- **Manuscript and figures (`paper/`):** Copyright © 2026 Abhijit Gupta. All rights reserved. Preprint distributed under the arXiv.org perpetual, non-exclusive license; journal versions subject to publisher terms.
- **Third-party raw data (`study/data/`):** Frozen snapshots from the public [`pysystemtrade`](https://github.com/pst-group/pysystemtrade) multiple-price archive (commit `bbf5cf823e16be1cca27493a94099eb8cf33f6e7`), subject to upstream terms.
