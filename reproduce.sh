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

echo "==> Regenerating vector PDF figures"
"$PYTHON" "$ROOT/study/roll_figures.py" --study "$ROOT/study" --out "$ROOT/paper"

echo "==> Rebuilding manuscript PDF and arXiv submission tarball"
(
  cd "$ROOT/paper"
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  rm -f main.aux main.log main.out
  COPYFILE_DISABLE=1 tar -czf arxiv_submission.tar.gz main.tex canola_roll.pdf target_results.pdf roll_controls.pdf
)

echo "Done: paper/main.pdf and paper/arxiv_submission.tar.gz rebuilt cleanly."
