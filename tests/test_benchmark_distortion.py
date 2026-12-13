"""Automated verification tests for the multi-convention benchmark distortion study."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = REPO_ROOT / "study"
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from benchmark_distortion import (  # noqa: E402
    CONVENTIONS,
    MODELS,
    build_asset_panel,
    mlp_loss_and_grad,
    verify_target_identities,
)
from panel_econometrics import rank_reversal_audit  # noqa: E402


def test_mlp_analytical_gradients_match_finite_differences() -> None:
    """Verify exact analytical MLP gradients against central finite differences."""
    rng = np.random.default_rng(777)
    n, d, h = 40, 6, 8
    X = rng.normal(size=(n, d))
    y = rng.normal(size=(n,))
    w = rng.uniform(0.5, 1.5, size=(n,))
    w /= w.sum()
    params = {
        "W1": rng.normal(0.0, 0.3, size=(d, h)),
        "b1": rng.normal(0.0, 0.1, size=(h,)),
        "w2": rng.normal(0.0, 0.3, size=(h,)),
        "b2": rng.normal(0.0, 0.1, size=(1,)),
        "w_lin": rng.normal(0.0, 0.2, size=(d,)),
    }
    _, grads = mlp_loss_and_grad(params, X, y, w, l2=0.05)

    eps = 1e-6
    max_err = 0.0
    for key, arr in params.items():
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = arr[idx]
            arr[idx] = orig + eps
            loss_plus, _ = mlp_loss_and_grad(params, X, y, w, l2=0.05)
            arr[idx] = orig - eps
            loss_minus, _ = mlp_loss_and_grad(params, X, y, w, l2=0.05)
            arr[idx] = orig
            num_grad = (loss_plus - loss_minus) / (2.0 * eps)
            max_err = max(max_err, abs(num_grad - float(grads[key][idx])))
            it.iternext()
    assert max_err < 1e-7, f"MLP gradient mismatch: max_err={max_err:.3e}"


def test_strict_causal_feature_invariance_under_future_perturbation(tmp_path: Path) -> None:
    """Perturbing raw futures quotes strictly after cutoff t0 must not alter features at t <= t0."""
    src = STUDY_DIR / "data" / "raw" / "CANOLA.csv.gz"
    df_base, _ = build_asset_panel(src, "CANOLA")

    raw = pd.read_csv(src, parse_dates=["DATETIME"])
    cutoff = pd.Timestamp("2020-06-30")
    raw_pert = raw.copy()
    future_mask = raw_pert["DATETIME"].dt.normalize() > cutoff
    for col in ("PRICE", "CARRY", "FORWARD"):
        raw_pert.loc[future_mask, col] = pd.to_numeric(raw_pert.loc[future_mask, col], errors="coerce") * 2.5 + 100.0
    pert_path = tmp_path / "CANOLA_pert.csv.gz"
    raw_pert.to_csv(pert_path, index=False, compression="gzip")

    df_pert, _ = build_asset_panel(pert_path, "CANOLA")
    cols = ["h1", "h5", "h22", "scale", "carry", "forward", "forward_jump", "roll_bin"]
    pre_base = df_base[df_base["date"] <= cutoff].sort_values(["horizon", "date"]).reset_index(drop=True)
    pre_pert = df_pert[df_pert["date"] <= cutoff].sort_values(["horizon", "date"]).reset_index(drop=True)
    assert len(pre_base) == len(pre_pert) and len(pre_base) > 1000
    for c in cols:
        assert np.allclose(pre_base[c].to_numpy(), pre_pert[c].to_numpy(), rtol=0.0, atol=1e-12), f"Leakage in {c}"


def test_exact_target_identities_on_canola_panel() -> None:
    """Verify exact Proposition 2 non-switch coincidence and active_quote = panama + roll_jump."""
    df, _ = build_asset_panel(STUDY_DIR / "data" / "raw" / "CANOLA.csv.gz", "CANOLA")
    ident = verify_target_identities(df)
    assert ident["max_nonswitch_diff_all"] < 1e-10
    assert ident["max_quote_equals_panama_plus_rolljump_err"] < 1e-12


def test_persisted_benchmark_distortion_outputs_and_identities() -> None:
    """Verify persisted benchmark distortion CSVs, Proposition 1 identity, and rank reversals."""
    res_dir = STUDY_DIR / "results" / "benchmark_distortion"
    required = [
        "metadata.json",
        "leaderboard.csv",
        "bootstrap_gains.csv",
        "horizon_gains.csv",
        "mcs_results.csv",
        "clark_west_results.csv",
        "hln_dm_results.csv",
        "rank_reversal_summary.csv",
        "rank_reversal_flips.csv",
        "mse_bias_decomposition.csv",
        "economic_value.csv",
        "rolling_yearly_stability.csv",
    ]
    for name in required:
        p = res_dir / name
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty output {p}"

    meta = json.loads((res_dir / "metadata.json").read_text())
    assert meta["n_markets"] == 17
    assert meta["identities"]["max_nonswitch_diff_all"] < 1e-10
    assert meta["identities"]["max_quote_equals_panama_plus_rolljump_err"] < 1e-12

    lb = pd.read_csv(res_dir / "leaderboard.csv")
    core_lb = lb[(lb["protocol"] == "core_2021_2023") & (lb["support"] == "full_support")]
    assert set(core_lb["convention"]) == set(CONVENTIONS)
    assert set(core_lb["model"]) == set(MODELS)
    assert np.isfinite(core_lb["gain_pct"]).all()

    # Exact Proposition 1 MSE-bias decomposition identity across all saved rows
    dec = pd.read_csv(res_dir / "mse_bias_decomposition.csv")
    assert (dec["max_identity_rel_err"] < 1e-11).all()
    assert np.allclose(
        dec["r2_quote_pct"].to_numpy(),
        dec["r2_roll_bias_pct"].to_numpy() + dec["r2_true_price_pct"].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )

    # Confirm rank-reversal audit matches leaderboard recomputation and detects top-1 flip
    r_sum, _ = rank_reversal_audit(core_lb, reference_convention="active_quote", metric_col="gain_pct")
    for conv in ("fixed_contract", "panama", "ratio"):
        row = r_sum[r_sum["convention"] == conv].iloc[0]
        assert bool(row["top1_flipped"]), f"Expected top-1 reversal for {conv}"
        assert int(row["pairwise_flips"]) >= 8


def test_new_vector_pdf_figures_exist() -> None:
    """Ensure all 3 new Option B vector PDF figures exist and are non-empty."""
    paper_dir = REPO_ROOT / "paper"
    for name in (
        "convention_leaderboard.pdf",
        "mse_bias_decomposition.pdf",
        "rolling_stability.pdf",
    ):
        p = paper_dir / name
        assert p.exists() and p.stat().st_size > 5000, f"Missing or tiny PDF figure {p}"
