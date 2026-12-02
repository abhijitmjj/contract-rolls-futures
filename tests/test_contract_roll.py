"""Automated verification tests for the contract-rolls-futures study."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = REPO_ROOT / "study"


def test_raw_data_manifest_checksums() -> None:
    """Verify all 24 frozen pysystemtrade raw archives match manifest hashes."""
    proc = subprocess.run(
        [sys.executable, str(STUDY_DIR / "get_data.py")],
        cwd=STUDY_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_curve_score_creates_missing_output_dir(tmp_path: Path) -> None:
    """Regression test: curve_score.py must create a nonexistent --out directory."""
    missing_out = tmp_path / "nested" / "curve_scores_out"
    assert not missing_out.exists()
    proc = subprocess.run(
        [
            sys.executable,
            str(STUDY_DIR / "curve_score.py"),
            "--forecasts",
            str(STUDY_DIR / "results" / "dated.csv.gz"),
            "--out",
            str(missing_out),
            "--draws",
            "25",
        ],
        cwd=STUDY_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert (missing_out / "aggregate.csv").exists()
    assert (missing_out / "cell_mse.csv").exists()
    assert (missing_out / "roll_scopes.csv").exists()


def test_headline_results_match_paper() -> None:
    """Cross-check archived headline figures against the manuscript tables/prose."""
    agg = pd.read_csv(STUDY_DIR / "results" / "aggregate.csv")
    aq_b = agg.loc[
        agg["target"].eq("active_quote")
        & agg["comparator"].eq("simple_selected")
        & agg["block"].eq(22)
    ].iloc[0]
    fc_b = agg.loc[
        agg["target"].eq("fixed_contract")
        & agg["comparator"].eq("simple_selected")
        & agg["block"].eq(22)
    ].iloc[0]
    assert abs(float(aq_b["gain_pct"]) - 1.59) < 0.02
    assert abs(float(fc_b["gain_pct"]) - (-0.05)) < 0.02

    controls = pd.read_csv(STUDY_DIR / "results" / "roll_control_scores.csv")
    j_vs_b = controls.loc[
        controls["model"].eq("jump_unit")
        & controls["comparator"].eq("simple_selected")
        & controls["block"].eq(22)
    ].iloc[0]
    assert abs(float(j_vs_b["gain_pct"]) - 1.89) < 0.02


def test_paper_and_arxiv_tarball_exist() -> None:
    """Ensure compiled PDF, all 3 figures, and arXiv tarball are present."""
    paper_dir = REPO_ROOT / "paper"
    for name in [
        "main.tex",
        "main.pdf",
        "canola_roll.pdf",
        "target_results.pdf",
        "roll_controls.pdf",
        "arxiv_submission.tar.gz",
    ]:
        p = paper_dir / name
        assert p.exists() and p.stat().st_size > 1000, f"Missing or empty {p}"
