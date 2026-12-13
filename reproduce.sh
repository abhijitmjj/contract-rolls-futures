#!/usr/bin/env sh
set -eu

PYTHON="${PYTHON:-python}"
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

echo "==> Verifying frozen pysystemtrade raw data"
(cd "$ROOT/study" && "$PYTHON" get_data.py)

echo "==> Fitting curve models and simple benchmarks (17 eligible markets)"
(cd "$ROOT/study" && "$PYTHON" curve_fit.py)

echo "==> Scoring active-quote and fixed-contract targets"
(cd "$ROOT/study" && "$PYTHON" curve_score.py)

echo "==> Running post hoc roll-aware controls and switch diagnostics"
(cd "$ROOT/study" && "$PYTHON" roll_controls.py && "$PYTHON" roll_diagnostic.py)

echo "==> Running paired target-gain contrast and contract-ID audit"
"$PYTHON" "$ROOT/study/contract_audit.py" --study "$ROOT/study" --out "$ROOT/study/results"

echo "==> Running multi-convention, multi-model benchmark distortion study (2021-2023 & 2016-2023)"
(cd "$ROOT/study" && "$PYTHON" benchmark_distortion.py)

echo "==> Regenerating vector PDF figures"
"$PYTHON" "$ROOT/study/roll_figures.py" --study "$ROOT/study" --out "$ROOT/paper"
"$PYTHON" "$ROOT/study/distortion_figures.py" --results "$ROOT/study/results/benchmark_distortion" --out "$ROOT/paper"

echo "==> Rebuilding manuscript PDF and arXiv submission tarball"
(
  cd "$ROOT/paper"
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  bibtex main >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  COPYFILE_DISABLE=1 tar -czf arxiv_submission.tar.gz \
    main.tex main.bbl references.bib \
    canola_roll.pdf target_results.pdf roll_controls.pdf \
    convention_leaderboard.pdf mse_bias_decomposition.pdf rolling_stability.pdf
  rm -f main.aux main.bbl main.blg main.log main.out
)

echo "Done: paper/main.pdf and paper/arxiv_submission.tar.gz rebuilt cleanly."
