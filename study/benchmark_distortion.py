"""Multi-convention, multi-model futures benchmark distortion study.

Evaluates 8 forecasting models across 6 model families:
  1. persistence   (naive zero-change benchmark)
  2. ar_ridge      (per-market AR(1,5,22) Ridge, expanded penalty grid)
  3. roll_rule     (zero-parameter ex-ante mechanical roll-jump rule J_{t,q})
  4. curve_ridge   (pooled piecewise-linear curve + roll Ridge)
  5. rff_price     (nonlinear RBF Random Fourier Features, price-only)
  6. rff_curve     (nonlinear RBF Random Fourier Features, curve + roll)
  7. mlp_price     (2-layer residual tanh MLP, price-only, 3-seed ensemble)
  8. mlp_curve     (2-layer residual tanh MLP, curve + roll, 3-seed ensemble)

Across 4 strictly causal futures rollover target conventions:
  - active_quote   : P_{t+q} - P_t (unadjusted front-month spliced quote)
  - fixed_contract : mark(t+q, C_t) - P_t (origin delivery contract held to t+q)
  - panama         : sum_{s=t+1}^{t+q} r_s (causal additive roll-free continuous)
  - ratio          : P_t * (prod_{s=t+1}^{t+q} m_s - 1) (causal multiplicative continuous)

Under two strictly date-purged out-of-sample protocols across all 17 markets:
  - core_2021_2023    : train <= 2019, val = 2020, test = 2021-2023
  - rolling_2016_2023 : annual expanding window, for each y in 2016..2023,
                        train <= y-2, val = y-1, test = y
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from curve_features import HORIZONS, ROLES, delivery_date, mark
from panel_econometrics import (
    clark_west_from_series,
    contiguous_segments,
    equal_cell_bootstrap_gains,
    hln_dm_from_diff,
    holm_adjust,
    model_confidence_set,
    rank_reversal_audit,
)

CONVENTIONS: tuple[str, ...] = ("active_quote", "fixed_contract", "panama", "ratio")
MODELS: tuple[str, ...] = (
    "persistence",
    "ar_ridge",
    "roll_rule",
    "curve_ridge",
    "rff_price",
    "rff_curve",
    "mlp_price",
    "mlp_curve",
)
PRICE_FEATURES: tuple[str, ...] = ("h1", "h5", "h22")
CURVE_FEATURES: tuple[str, ...] = ("h1", "h5", "h22", "carry", "forward", "jump")
CORE_YEARS: tuple[int, ...] = (2021, 2022, 2023)
ROLLING_YEARS: tuple[int, ...] = (2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023)
AR_PENALTIES: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
CURVE_PENALTIES: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
RFF_PENALTIES: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
MLP_SEEDS: tuple[int, ...] = (101, 202, 303)


def load_daily_market_frame(frame_path: Path, asset: str) -> pd.DataFrame:
    """Load weekday deduplicated quotes and strictly causal daily roll decomposition."""
    x = pd.read_csv(frame_path, parse_dates=["DATETIME"])
    for role in ROLES:
        x[role] = pd.to_numeric(x[role], errors="coerce")
        x[role + "_CONTRACT"] = pd.to_numeric(x[role + "_CONTRACT"], errors="coerce")
    x = x.sort_values("DATETIME", kind="stable")
    x = x.loc[x["PRICE"].notna() & x["PRICE_CONTRACT"].notna()].copy()
    x["date"] = x["DATETIME"].dt.normalize()
    x = (
        x.loc[x["date"].dt.weekday < 5]
        .drop_duplicates("date", keep="last")
        .set_index("date")
        .sort_index()
    )
    x = x.loc["2004-01-01":"2023-12-31"].copy()
    if not x.index.is_unique or not x.index.is_monotonic_increasing:
        raise ValueError(f"Non-monotonic or duplicate dates for {asset}")

    price = x["PRICE"]
    out_mark = mark(x, x["PRICE_CONTRACT"].shift(1), 0)
    in_mark = mark(x, x["PRICE_CONTRACT"], -1)

    # Strictly causal 1-day fixed-contract return (exact match to curve_features.py)
    r_feat = out_mark - price.shift(1)
    # Full-coverage single-contract 1-day return (outgoing mark first, pre-roll incoming fallback)
    r_pan = r_feat.fillna(price - in_mark)
    g_pan = (price - out_mark).fillna(in_mark - price.shift(1))
    # Strictly positive multiplicative growth factor for ratio back-adjustment
    ratio_out = (out_mark / price.shift(1)).where((out_mark > 0.0) & (price.shift(1) > 0.0))
    ratio_in = (price / in_mark).where((price > 0.0) & (in_mark > 0.0))
    log_m = np.log(ratio_out).fillna(np.log(ratio_in))

    sigma = (
        r_feat.pow(2)
        .rolling(60, min_periods=40)
        .mean()
        .pow(0.5)
        .where(lambda v: v > 1e-10)
    )

    x["r_feat"] = r_feat
    x["r_pan"] = r_pan
    x["g_pan"] = g_pan
    x["log_m"] = log_m
    x["r_quote"] = price.diff()
    x["sigma"] = sigma
    x["rolled_today"] = x["PRICE_CONTRACT"].ne(x["PRICE_CONTRACT"].shift(1)) & x[
        "PRICE_CONTRACT"
    ].shift(1).notna()
    x["asset"] = asset
    return x


def build_asset_panel(frame_path: Path, asset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build multi-horizon feature/target panel and daily return frame for one asset."""
    x = load_daily_market_frame(frame_path, asset)
    price = x["PRICE"]
    r_feat = x["r_feat"]
    r_pan = x["r_pan"]
    g_pan = x["g_pan"]
    log_m = x["log_m"]
    sigma = x["sigma"]

    hist = pd.DataFrame(
        {f"h{n}": r_feat.rolling(n, min_periods=n).sum() / (sigma * np.sqrt(n)) for n in (1, 5, 22)},
        index=x.index,
    )
    date_s = pd.Series(x.index, index=x.index)
    delivery = delivery_date(x["PRICE_CONTRACT"])
    days = (delivery - date_s).dt.days
    bins = pd.cut(days, [-np.inf, 0, 30, 60, 90, 180, np.inf], labels=False)
    month_p = delivery.dt.year * 12 + delivery.dt.month

    slopes: dict[str, pd.Series] = {}
    for role in ("CARRY", "FORWARD"):
        other = delivery_date(x[role + "_CONTRACT"])
        gap = other.dt.year * 12 + other.dt.month - month_p
        slopes[role] = (price - x[role]) / gap.where(gap != 0)
    c_slope = slopes["CARRY"].fillna(slopes["FORWARD"])
    f_slope = slopes["FORWARD"].fillna(slopes["CARRY"])
    forward_jump = (x["FORWARD"] - price).where(
        x["FORWARD_CONTRACT"].ne(x["PRICE_CONTRACT"])
    ).fillna(0.0)
    switches = x["PRICE_CONTRACT"].ne(x["PRICE_CONTRACT"].shift()).cumsum()

    frames: list[pd.DataFrame] = []
    for q in HORIZONS:
        df = hist.copy()
        df["asset"] = asset
        df["date"] = date_s
        df["horizon"] = int(q)
        due = date_s.shift(-q)
        df["target_date"] = due
        df["year"] = date_s.dt.year
        df["target_year"] = due.dt.year
        df["price"] = price
        df["sigma_daily"] = sigma
        df["scale"] = sigma * np.sqrt(q)
        df["carry"] = c_slope * (12.0 * q / 252.0)
        df["forward"] = f_slope * (12.0 * q / 252.0)
        df["forward_jump"] = forward_jump
        df["roll_bin"] = bins
        df["switched"] = switches.ne(switches.shift(-q))

        # Four strictly causal target conventions
        df["active_quote"] = price.shift(-q) - price
        df["fixed_contract"] = mark(x, x["PRICE_CONTRACT"], q) - price
        df["panama"] = r_pan.rolling(q, min_periods=q).sum().shift(-q)
        df["roll_jump_actual"] = g_pan.rolling(q, min_periods=q).sum().shift(-q)
        df["ratio"] = price * np.expm1(log_m.rolling(q, min_periods=q).sum().shift(-q))

        # Keep rows with valid forecast-origin features and valid active_quote target
        df = df.dropna(
            subset=["h1", "h5", "h22", "scale", "carry", "forward", "roll_bin", "active_quote", "target_date"]
        ).copy()
        frames.append(df.reset_index(drop=True))

    daily_ret = x[["asset", "PRICE", "r_pan", "r_quote", "g_pan", "sigma", "rolled_today"]].reset_index()
    return pd.concat(frames, ignore_index=True), daily_ret


def verify_target_identities(panel: pd.DataFrame) -> dict[str, float]:
    """Assert exact algebraic identities on non-switch and Panama/roll-jump windows."""
    ns = (
        (~panel["switched"])
        & panel["active_quote"].notna()
        & panel["fixed_contract"].notna()
        & panel["panama"].notna()
        & panel["ratio"].notna()
    )
    max_ns_fc = float(np.max(np.abs(panel.loc[ns, "active_quote"] - panel.loc[ns, "fixed_contract"])))
    max_ns_pan = float(np.max(np.abs(panel.loc[ns, "active_quote"] - panel.loc[ns, "panama"])))
    max_ns_rat = float(np.max(np.abs(panel.loc[ns, "active_quote"] - panel.loc[ns, "ratio"])))
    max_ns_all = max(max_ns_fc, max_ns_pan, max_ns_rat)
    if max_ns_all > 1e-10:
        raise AssertionError(f"Non-switch identity violated: max diff = {max_ns_all:.3e}")

    ok_dec = panel["active_quote"].notna() & panel["panama"].notna() & panel["roll_jump_actual"].notna()
    max_dec = float(
        np.max(
            np.abs(
                panel.loc[ok_dec, "active_quote"]
                - (panel.loc[ok_dec, "panama"] + panel.loc[ok_dec, "roll_jump_actual"])
            )
        )
    )
    if max_dec > 1e-11:
        raise AssertionError(f"Active-quote decomposition identity violated: {max_dec:.3e}")

    return {
        "max_nonswitch_diff_fixed": max_ns_fc,
        "max_nonswitch_diff_panama": max_ns_pan,
        "max_nonswitch_diff_ratio": max_ns_rat,
        "max_nonswitch_diff_all": max_ns_all,
        "max_quote_equals_panama_plus_rolljump_err": max_dec,
        "n_nonswitch_verified": int(ns.sum()),
        "n_decomp_verified": int(ok_dec.sum()),
    }


def _equal_market_weights(assets: pd.Series) -> np.ndarray:
    counts = assets.groupby(assets).transform("size").to_numpy(dtype=float)
    n_markets = float(assets.nunique())
    return 1.0 / (counts * n_markets)


def _equal_market_geom_rmse(
    assets: pd.Series,
    actual: np.ndarray,
    pred: np.ndarray,
) -> float:
    """Validation objective: mean log-MSE across markets (scale invariant)."""
    sq = (actual - pred) ** 2
    df_tmp = pd.DataFrame({"asset": assets.to_numpy(), "sq": sq})
    means = df_tmp.groupby("asset")["sq"].mean()
    return float(0.5 * np.log(np.maximum(means.to_numpy(), 1e-30)).mean())


def _standardized_feature_matrix(
    df: pd.DataFrame,
    feature_names: Sequence[str],
    tr_mask: np.ndarray,
) -> np.ndarray:
    """Construct scale-normalized, training-standardized feature matrix."""
    cols: list[np.ndarray] = []
    scale = df["scale"].to_numpy(dtype=float)
    for key in feature_names:
        if key in ("h1", "h5", "h22"):
            v = df[key].to_numpy(dtype=float)
        else:
            v = df[key].to_numpy(dtype=float) / scale
        v = np.clip(v, -8.0, 8.0)
        mu = float(np.mean(v[tr_mask]))
        sd = float(np.std(v[tr_mask]))
        if sd < 1e-8:
            sd = 1.0
        cols.append(np.clip((v - mu) / sd, -8.0, 8.0))
    return np.column_stack(cols)


def _piecewise_feature_matrix(
    df: pd.DataFrame,
    feature_names: Sequence[str],
) -> np.ndarray:
    """Construct piecewise positive/negative scale-normalized features (as in curve_fit.py)."""
    cols: list[np.ndarray] = []
    scale = df["scale"].to_numpy(dtype=float)
    for key in feature_names:
        if key in ("h1", "h5", "h22"):
            v = np.clip(df[key].to_numpy(dtype=float), -8.0, 8.0)
        else:
            v = np.clip(df[key].to_numpy(dtype=float) / scale, -8.0, 8.0)
        cols.extend([np.maximum(v, 0.0), np.minimum(v, 0.0)])
    return np.column_stack(cols)


def fit_predict_ar_ridge(
    df: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
) -> np.ndarray:
    """Per-market AR(1,5,22) Ridge with expanded penalty grid chosen on validation."""
    preds = np.zeros(len(df), dtype=float)
    for _, idx in df.groupby("asset", sort=False).groups.items():
        pos = df.index.get_indexer(idx)
        tr_sub = tr_mask[pos]
        va_sub = va_mask[pos]
        if tr_sub.sum() < 20 or va_sub.sum() < 5:
            continue
        x_raw = df.iloc[pos][["h1", "h5", "h22"]].clip(-8.0, 8.0).to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(pos), dtype=float), x_raw])
        scale = df.iloc[pos]["scale"].to_numpy(dtype=float)
        actual = df.iloc[pos]["actual"].to_numpy(dtype=float)
        y = actual / scale

        X_tr = X[tr_sub]
        y_tr = y[tr_sub]
        n_tr = float(len(y_tr))
        xtx = (X_tr.T @ X_tr) / n_tr
        xty = (X_tr.T @ y_tr) / n_tr

        best_val = np.inf
        best_pred = np.zeros(len(pos), dtype=float)
        for lam in AR_PENALTIES:
            pen = np.diag([1e-8, lam, lam, lam])
            beta = np.linalg.solve(xtx + pen, xty)
            cand = scale * (X @ beta)
            val_mse = float(np.mean((actual[va_sub] - cand[va_sub]) ** 2))
            if val_mse < best_val:
                best_val = val_mse
                best_pred = cand
        preds[pos] = best_pred
    return preds


def fit_predict_curve_ridge(
    df: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    """Pooled piecewise-linear curve + roll Ridge with validation penalty selection."""
    X = _piecewise_feature_matrix(df, CURVE_FEATURES)
    X = np.column_stack([np.ones(len(df), dtype=float), X])
    scale = df["scale"].to_numpy(dtype=float)
    actual = df["actual"].to_numpy(dtype=float)
    y = actual / scale
    w_tr = _equal_market_weights(df.loc[tr_mask, "asset"])

    X_tr = X[tr_mask]
    y_tr = y[tr_mask]
    xtx = (X_tr.T * w_tr) @ X_tr
    xty = X_tr.T @ (w_tr * y_tr)
    va_assets = df.loc[va_mask, "asset"]

    best_score = np.inf
    best_pred = np.zeros(len(df), dtype=float)
    best_lam = CURVE_PENALTIES[-1]
    eye = np.eye(X.shape[1], dtype=float)
    eye[0, 0] = 1e-6

    for lam in CURVE_PENALTIES:
        beta = np.linalg.solve(xtx + lam * eye, xty)
        cand = scale * (X @ beta)
        score = _equal_market_geom_rmse(va_assets, actual[va_mask], cand[va_mask])
        if score < best_score:
            best_score = score
            best_pred = cand
            best_lam = lam
    return best_pred, {"penalty": float(best_lam), "val_log_rmse": float(best_score)}


def fit_predict_rff(
    df: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    feature_names: Sequence[str],
    seed: int,
    n_features: int = 64,
) -> tuple[np.ndarray, dict[str, object]]:
    """Deterministic RBF Random Fourier Features + linear skip Ridge regression."""
    Z = _standardized_feature_matrix(df, feature_names, tr_mask)
    d = Z.shape[1]
    rng = np.random.default_rng(seed)
    gamma = 1.0 / np.sqrt(float(d))
    W = rng.normal(0.0, gamma, size=(d, n_features))
    b = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_features))
    Phi = np.sqrt(2.0 / n_features) * np.cos(Z @ W + b)
    X = np.column_stack([np.ones(len(df), dtype=float), Z, Phi])

    scale = df["scale"].to_numpy(dtype=float)
    actual = df["actual"].to_numpy(dtype=float)
    y = actual / scale
    w_tr = _equal_market_weights(df.loc[tr_mask, "asset"])

    X_tr = X[tr_mask]
    y_tr = y[tr_mask]
    xtx = (X_tr.T * w_tr) @ X_tr
    xty = X_tr.T @ (w_tr * y_tr)
    va_assets = df.loc[va_mask, "asset"]

    eye = np.eye(X.shape[1], dtype=float)
    eye[0, 0] = 1e-6
    best_score = np.inf
    best_pred = np.zeros(len(df), dtype=float)
    best_lam = RFF_PENALTIES[-1]

    for lam in RFF_PENALTIES:
        beta = np.linalg.solve(xtx + lam * eye, xty)
        cand = scale * (X @ beta)
        score = _equal_market_geom_rmse(va_assets, actual[va_mask], cand[va_mask])
        if score < best_score:
            best_score = score
            best_pred = cand
            best_lam = lam
    return best_pred, {"penalty": float(best_lam), "val_log_rmse": float(best_score)}


def mlp_forward(params: dict[str, np.ndarray], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward pass for 2-layer residual tanh MLP: y_hat = X @ w_lin + tanh(X @ W1 + b1) @ w2 + b2."""
    h = np.tanh(X @ params["W1"] + params["b1"])
    out = X @ params["w_lin"] + h @ params["w2"] + params["b2"][0]
    return out, h


def mlp_loss_and_grad(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    l2: float,
) -> tuple[float, dict[str, np.ndarray]]:
    """Weighted MSE + L2 regularization objective and exact analytical gradients."""
    pred, h = mlp_forward(params, X)
    err = pred - y
    data_loss = float(np.sum(weights * (err ** 2)))
    reg_loss = 0.5 * l2 * float(
        np.sum(params["W1"] ** 2) + np.sum(params["w2"] ** 2) + np.sum(params["w_lin"] ** 2)
    )
    loss = data_loss + reg_loss

    d_out = 2.0 * weights * err  # shape (N,)
    g_b2 = np.array([float(np.sum(d_out))], dtype=float)
    g_w_lin = X.T @ d_out + l2 * params["w_lin"]
    g_w2 = h.T @ d_out + l2 * params["w2"]
    d_h = np.outer(d_out, params["w2"])
    d_z1 = d_h * (1.0 - h ** 2)
    g_W1 = X.T @ d_z1 + l2 * params["W1"]
    g_b1 = np.sum(d_z1, axis=0)

    grads = {
        "W1": g_W1,
        "b1": g_b1,
        "w2": g_w2,
        "b2": g_b2,
        "w_lin": g_w_lin,
    }
    return loss, grads


def _train_single_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    actual_va: np.ndarray,
    scale_va: np.ndarray,
    va_assets: pd.Series,
    X_all: np.ndarray,
    scale_all: np.ndarray,
    seed: int,
    hidden_dim: int = 24,
    l2: float = 1e-2,
    lr: float = 0.02,
    steps: int = 100,
) -> tuple[np.ndarray, float]:
    """Train one deterministic residual tanh MLP with AdamW + validation early stopping."""
    rng = np.random.default_rng(seed)
    d = X_tr.shape[1]
    params = {
        "W1": rng.normal(0.0, 0.5 / np.sqrt(d), size=(d, hidden_dim)),
        "b1": np.zeros(hidden_dim, dtype=float),
        "w2": rng.normal(0.0, 0.1 / np.sqrt(hidden_dim), size=(hidden_dim,)),
        "b2": np.zeros(1, dtype=float),
        "w_lin": np.zeros(d, dtype=float),
    }
    m_state = {k: np.zeros_like(v) for k, v in params.items()}
    v_state = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_score = np.inf
    best_params = {k: v.copy() for k, v in params.items()}

    for step in range(1, steps + 1):
        _, grads = mlp_loss_and_grad(params, X_tr, y_tr, w_tr, l2=l2)
        step_lr = lr * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / max(steps, 1)))
        b1_corr = 1.0 - beta1 ** step
        b2_corr = 1.0 - beta2 ** step
        for k in params:
            m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * grads[k]
            v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (grads[k] ** 2)
            m_hat = m_state[k] / b1_corr
            v_hat = v_state[k] / b2_corr
            params[k] -= step_lr * m_hat / (np.sqrt(v_hat) + eps)

        if step % 5 == 0 or step == steps:
            va_out, _ = mlp_forward(params, X_va)
            score = _equal_market_geom_rmse(va_assets, actual_va, scale_va * va_out)
            if score < best_score:
                best_score = score
                best_params = {k: v.copy() for k, v in params.items()}

    all_out, _ = mlp_forward(best_params, X_all)
    return scale_all * all_out, float(best_score)


def fit_predict_mlp_ensemble(
    df: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    feature_names: Sequence[str],
    seed_offset: int,
    steps: int = 100,
) -> tuple[np.ndarray, dict[str, object]]:
    """3-seed residual tanh MLP ensemble with validation early stopping."""
    Z = _standardized_feature_matrix(df, feature_names, tr_mask)
    scale = df["scale"].to_numpy(dtype=float)
    actual = df["actual"].to_numpy(dtype=float)
    y = actual / scale
    w_tr = _equal_market_weights(df.loc[tr_mask, "asset"])
    va_assets = df.loc[va_mask, "asset"]

    seed_preds: list[np.ndarray] = []
    seed_scores: list[float] = []
    for s in MLP_SEEDS:
        p, sc = _train_single_mlp(
            X_tr=Z[tr_mask],
            y_tr=y[tr_mask],
            w_tr=w_tr,
            X_va=Z[va_mask],
            actual_va=actual[va_mask],
            scale_va=scale[va_mask],
            va_assets=va_assets,
            X_all=Z,
            scale_all=scale,
            seed=int(s + seed_offset),
            steps=steps,
        )
        seed_preds.append(p)
        seed_scores.append(sc)
    ens_pred = np.mean(seed_preds, axis=0)
    ens_val = _equal_market_geom_rmse(va_assets, actual[va_mask], ens_pred[va_mask])
    return ens_pred, {
        "val_log_rmse_ens": float(ens_val),
        "val_log_rmse_mean_seed": float(np.mean(seed_scores)),
    }


def add_causal_jump_feature(df: pd.DataFrame, tr_mask: np.ndarray) -> pd.Series:
    """Compute ex-ante expected roll jump J_{t,q} using strictly training-split switch rates."""
    jump = pd.Series(0.0, index=df.index, dtype=float)
    for _, idx in df.groupby("asset", sort=False).groups.items():
        pos = df.index.get_indexer(idx)
        sub = df.iloc[pos]
        tr_sub = tr_mask[pos]
        uncond = float(sub.loc[tr_sub, "switched"].mean()) if tr_sub.any() else 0.0
        agg = sub.loc[tr_sub].groupby("roll_bin")["switched"].agg(["sum", "size"])
        prob = (agg["sum"] + 10.0 * uncond) / (agg["size"] + 10.0)
        p_map = sub["roll_bin"].map(prob).fillna(uncond).to_numpy(dtype=float)
        jump.iloc[pos] = sub["forward_jump"].to_numpy(dtype=float) * p_map
    return jump


def run_split_fits(
    panel: pd.DataFrame,
    train_end_year: int,
    val_year: int,
    test_years: Sequence[int],
    protocol_name: str,
    mlp_steps: int = 100,
) -> pd.DataFrame:
    """Fit all 8 models across all 4 conventions and 3 horizons for one purged split."""
    outputs: list[pd.DataFrame] = []
    test_year_set = set(int(y) for y in test_years)

    # Strictly purged split assignment: realization date (target_year) never crosses split boundary
    split_col = np.full(len(panel), "unused", dtype=object)
    yr = panel["year"].to_numpy(dtype=int)
    tyr = panel["target_year"].to_numpy(dtype=int)
    split_col[(yr <= train_end_year) & (tyr <= train_end_year)] = "train"
    split_col[(yr == val_year) & (tyr == val_year)] = "validation"
    split_col[np.isin(yr, list(test_year_set)) & (tyr == yr)] = "test"

    base = panel.loc[split_col != "unused"].copy()
    base["split"] = split_col[split_col != "unused"]

    for conv_idx, conv in enumerate(CONVENTIONS):
        df_c = base.dropna(subset=[conv]).copy()
        df_c["actual"] = df_c[conv].to_numpy(dtype=float)

        for q in HORIZONS:
            g = df_c[df_c["horizon"] == q].copy().reset_index(drop=True)
            tr_mask = g["split"].eq("train").to_numpy()
            va_mask = g["split"].eq("validation").to_numpy()
            te_mask = g["split"].eq("test").to_numpy()
            if not te_mask.any():
                continue

            g["jump"] = add_causal_jump_feature(g, tr_mask)
            g["persistence"] = 0.0
            g["roll_rule"] = g["jump"].to_numpy(dtype=float)
            g["ar_ridge"] = fit_predict_ar_ridge(g, tr_mask, va_mask)
            g["curve_ridge"], _ = fit_predict_curve_ridge(g, tr_mask, va_mask)

            seed_base = 50000 * conv_idx + 1000 * int(q) + 17 * int(val_year)
            g["rff_price"], _ = fit_predict_rff(g, tr_mask, va_mask, PRICE_FEATURES, seed=seed_base + 1)
            g["rff_curve"], _ = fit_predict_rff(g, tr_mask, va_mask, CURVE_FEATURES, seed=seed_base + 2)
            g["mlp_price"], _ = fit_predict_mlp_ensemble(
                g, tr_mask, va_mask, PRICE_FEATURES, seed_offset=seed_base + 10, steps=mlp_steps
            )
            g["mlp_curve"], _ = fit_predict_mlp_ensemble(
                g, tr_mask, va_mask, CURVE_FEATURES, seed_offset=seed_base + 20, steps=mlp_steps
            )

            keep_cols = [
                "asset",
                "horizon",
                "year",
                "date",
                "target_date",
                "switched",
                "price",
                "sigma_daily",
                "scale",
                "actual",
                "active_quote",
                "fixed_contract",
                "panama",
                "ratio",
                "roll_jump_actual",
                *MODELS,
            ]
            sub_te = g.loc[te_mask, keep_cols].copy()
            sub_te.insert(0, "convention", conv)
            sub_te.insert(0, "protocol", protocol_name)
            outputs.append(sub_te)

    return pd.concat(outputs, ignore_index=True)


def compute_econometric_suite(
    preds: pd.DataFrame,
    years: Sequence[int],
    protocol_name: str,
    support_label: str,
    draws: int = 4999,
) -> dict[str, pd.DataFrame]:
    """Compute bootstrap gains, CW, HLN-DM, Hansen MCS, and rank-reversal tables."""
    gain_frames: list[pd.DataFrame] = []
    mcs_frames: list[pd.DataFrame] = []
    cw_rows: list[dict[str, object]] = []
    hln_rows: list[dict[str, object]] = []
    horizon_rows: list[dict[str, object]] = []

    for conv_idx, conv in enumerate(CONVENTIONS):
        sub = preds[preds["convention"] == conv].copy()
        if sub.empty:
            continue

        # 1. Equal-cell geometric RMSE gains vs persistence and ar_ridge
        g_df = equal_cell_bootstrap_gains(
            sub,
            models=MODELS,
            comparators=("persistence", "ar_ridge"),
            years=years,
            block_lengths=(22, 44),
            draws=draws,
            seed_base=42000 + 100 * conv_idx,
        )
        g_df.insert(0, "convention", conv)
        g_df.insert(0, "support", support_label)
        g_df.insert(0, "protocol", protocol_name)
        gain_frames.append(g_df)

        # Horizon-specific equal-cell geometric RMSE gains vs persistence
        for q in HORIZONS:
            hq = sub[sub["horizon"] == q]
            sq = hq[["asset", "year"]].copy()
            for m in MODELS:
                sq[m] = (hq["actual"].to_numpy() - hq[m].to_numpy()) ** 2
            cells_q = sq.groupby(["asset", "year"])[list(MODELS)].mean()
            for m in MODELS:
                ratio = cells_q[m] / cells_q["persistence"]
                valid = (cells_q[m] > 0.0) & (cells_q["persistence"] > 0.0)
                gain_q = float(-100.0 * np.expm1(0.5 * np.log(ratio[valid]).mean()))
                horizon_rows.append(
                    {
                        "protocol": protocol_name,
                        "support": support_label,
                        "convention": conv,
                        "horizon": int(q),
                        "model": m,
                        "gain_vs_persistence_pct": gain_q,
                        "observations": int(len(hq)),
                    }
                )

        # 2. Persistence-normalized daily cross-market panel for CW, HLN-DM, and Hansen MCS
        sub["sq_persistence"] = sub["actual"].to_numpy() ** 2
        cell_scale = sub.groupby(["asset", "horizon"])["sq_persistence"].transform("mean")
        for m in MODELS:
            sub[f"norm_{m}"] = ((sub["actual"] - sub[m]) ** 2) / cell_scale

        for scope_label, scope_df in [("all", sub)] + [(str(q), sub[sub["horizon"] == q]) for q in HORIZONS]:
            daily_loss = scope_df.groupby("date", sort=True)[[f"norm_{m}" for m in MODELS]].mean()
            segs = contiguous_segments(daily_loss.index)
            bw_h = 22 if scope_label == "all" else int(scope_label)

            # Hansen (2011) MCS
            mcs_df = model_confidence_set(
                daily_loss.to_numpy(),
                list(MODELS),
                block_len=22,
                draws=draws,
                seed=77000 + 100 * conv_idx + (0 if scope_label == "all" else int(scope_label)),
                segments=segs,
            )
            mcs_df.insert(0, "horizon", scope_label)
            mcs_df.insert(0, "convention", conv)
            mcs_df.insert(0, "support", support_label)
            mcs_df.insert(0, "protocol", protocol_name)
            mcs_frames.append(mcs_df)

            # Clark-West nested test vs persistence (f_t = 2 * y * yhat normalized by cell persistence MSE)
            for m in MODELS:
                if m == "persistence":
                    continue
                cw_cell = (2.0 * scope_df["actual"] * scope_df[m]) / scope_df.groupby(
                    ["asset", "horizon"]
                )["sq_persistence"].transform("mean")
                cw_daily = cw_cell.groupby(scope_df["date"]).mean().sort_index()
                res_h = clark_west_from_series(cw_daily.to_numpy(), horizon=bw_h, segments=segs, bandwidth=bw_h)
                res_22 = clark_west_from_series(cw_daily.to_numpy(), horizon=bw_h, segments=segs, bandwidth=22)
                cw_rows.append(
                    {
                        "protocol": protocol_name,
                        "support": support_label,
                        "convention": conv,
                        "horizon": scope_label,
                        "model": m,
                        "days": int(res_h["days"]),
                        "cw_mean_norm": res_h["cw_mean"],
                        "cw_stat_h": res_h["cw_stat"],
                        "p_cw_one_sided_h": res_h["p_one_sided"],
                        "cw_stat_bw22": res_22["cw_stat"],
                        "p_cw_one_sided_bw22": res_22["p_one_sided"],
                    }
                )

            # HLN-DM tests vs persistence and vs ar_ridge
            for comp in ("persistence", "ar_ridge"):
                for m in MODELS:
                    if m == comp:
                        continue
                    diff_daily = (daily_loss[f"norm_{comp}"] - daily_loss[f"norm_{m}"]).to_numpy()
                    res_h = hln_dm_from_diff(diff_daily, horizon=bw_h, segments=segs, bandwidth=bw_h)
                    res_22 = hln_dm_from_diff(diff_daily, horizon=bw_h, segments=segs, bandwidth=22)
                    hln_rows.append(
                        {
                            "protocol": protocol_name,
                            "support": support_label,
                            "convention": conv,
                            "horizon": scope_label,
                            "model": m,
                            "comparator": comp,
                            "days": int(res_h["days"]),
                            "mean_norm_diff": res_h["mean_diff"],
                            "hln_stat_h": res_h["hln_stat"],
                            "p_hln_two_sided_h": res_h["p_two_sided"],
                            "hln_stat_bw22": res_22["hln_stat"],
                            "p_hln_two_sided_bw22": res_22["p_two_sided"],
                        }
                    )

    gains_df = pd.concat(gain_frames, ignore_index=True)
    mcs_df_all = pd.concat(mcs_frames, ignore_index=True)
    cw_df = pd.DataFrame(cw_rows)
    hln_df = pd.DataFrame(hln_rows)
    horizon_df = pd.DataFrame(horizon_rows)

    cw_df["p_cw_holm_bw22"] = cw_df.groupby(["convention", "horizon"])["p_cw_one_sided_bw22"].transform(holm_adjust)
    hln_df["p_hln_holm_bw22"] = hln_df.groupby(["convention", "horizon", "comparator"])[
        "p_hln_two_sided_bw22"
    ].transform(holm_adjust)

    # 3. Build headline leaderboard (block=22, vs persistence) & rank-reversal audit
    lb = gains_df[
        (gains_df["block"] == 22) & (gains_df["comparator"] == "persistence")
    ].copy()
    mcs_all = mcs_df_all[mcs_df_all["horizon"] == "all"][
        ["convention", "model", "mcs_rank", "mcs_p_value", "in_mcs_90", "in_mcs_95"]
    ]
    lb = lb.merge(mcs_all, on=["convention", "model"], how="left")
    lb["rmse_rank"] = lb.groupby("convention")["gain_pct"].rank(ascending=False, method="min").astype(int)

    rank_summary, rank_flips = rank_reversal_audit(lb, reference_convention="active_quote", metric_col="gain_pct")
    rank_summary.insert(0, "support", support_label)
    rank_summary.insert(0, "protocol", protocol_name)
    if not rank_flips.empty:
        rank_flips.insert(0, "support", support_label)
        rank_flips.insert(0, "protocol", protocol_name)

    return {
        "gains": gains_df,
        "leaderboard": lb,
        "horizon_gains": horizon_df,
        "mcs": mcs_df_all,
        "clark_west": cw_df,
        "hln_dm": hln_df,
        "rank_summary": rank_summary,
        "rank_flips": rank_flips,
    }


def compute_exact_mse_decomposition(preds: pd.DataFrame, protocol_name: str) -> pd.DataFrame:
    """Verify exact Proposition 1 MSE-bias decomposition on active-quote-trained forecasts.

    For Y^quote = R + Y^panama, for every forecast y_hat:
      Delta_MSE^quote(y_hat) = 2 * E[y_hat * R] + Delta_MSE^panama(y_hat)
    Normalized by persistence MSE E[(Y^quote)^2] in each (asset, horizon) cell,
    gives exact OOS R^2 decomposition:
      R2_quote = R2_roll_bias + R2_true_price_signal
    """
    aq = preds[preds["convention"] == "active_quote"].dropna(
        subset=["active_quote", "panama", "roll_jump_actual"]
    ).copy()

    rows: list[dict[str, object]] = []
    for scope_label, sub in [("all", aq)] + [(str(q), aq[aq["horizon"] == q]) for q in HORIZONS]:
        for m in MODELS:
            # Compute cell-level normalized decomposition, then average across cells equally
            cell_records: list[dict[str, float]] = []
            max_cell_err = 0.0
            for (_, _), g in sub.groupby(["asset", "horizon"]):
                yq = g["active_quote"].to_numpy(dtype=float)
                yp = g["panama"].to_numpy(dtype=float)
                rj = g["roll_jump_actual"].to_numpy(dtype=float)
                yh = g[m].to_numpy(dtype=float)

                mse0_q = float(np.mean(yq ** 2))
                mse_q = float(np.mean((yq - yh) ** 2))
                mse0_p = float(np.mean(yp ** 2))
                mse_p = float(np.mean((yp - yh) ** 2))

                delta_q = mse0_q - mse_q
                delta_p = mse0_p - mse_p
                roll_bias = float(np.mean(2.0 * yh * rj))
                err = abs(delta_q - (roll_bias + delta_p)) / max(mse0_q, 1e-12)
                max_cell_err = max(max_cell_err, err)

                # Also record full 3-term MSE(y_hat; Y^quote) decomposition:
                # MSE^quote(yh) = MSE^panama(yh) + E[R^2] + 2 E[R (Y^panama - yh)]
                er2 = float(np.mean(rj ** 2))
                cross_ry = float(np.mean(2.0 * rj * yp))
                cross_r_err = float(np.mean(2.0 * rj * (yp - yh)))
                err3 = abs(mse_q - (mse_p + er2 + cross_r_err)) / max(mse0_q, 1e-12)
                max_cell_err = max(max_cell_err, err3)

                cell_records.append(
                    {
                        "r2_quote_pct": 100.0 * delta_q / mse0_q,
                        "r2_roll_bias_pct": 100.0 * roll_bias / mse0_q,
                        "r2_true_price_pct": 100.0 * delta_p / mse0_q,
                        "r2_panama_own_pct": 100.0 * delta_p / mse0_p,
                        "roll_var_share_pct": 100.0 * er2 / mse0_q,
                        "roll_price_cov_share_pct": 100.0 * cross_ry / mse0_q,
                        "rmse_gain_quote_pct": 100.0 * (1.0 - np.sqrt(mse_q / mse0_q)),
                        "rmse_gain_panama_pct": 100.0 * (1.0 - np.sqrt(mse_p / mse0_p)),
                    }
                )
            if max_cell_err > 1e-11:
                raise AssertionError(f"MSE decomposition identity error {max_cell_err:.3e} for {m}")
            cdf = pd.DataFrame(cell_records)
            r2_q = float(cdf["r2_quote_pct"].mean())
            r2_b = float(cdf["r2_roll_bias_pct"].mean())
            r2_t = float(cdf["r2_true_price_pct"].mean())
            rows.append(
                {
                    "protocol": protocol_name,
                    "horizon": scope_label,
                    "model": m,
                    "cells": int(len(cdf)),
                    "observations": int(len(sub)),
                    "r2_quote_pct": r2_q,
                    "r2_roll_bias_pct": r2_b,
                    "r2_true_price_pct": r2_t,
                    "r2_panama_own_pct": float(cdf["r2_panama_own_pct"].mean()),
                    "roll_bias_share_of_r2_pct": float(100.0 * r2_b / r2_q) if abs(r2_q) > 1e-6 else float("nan"),
                    "roll_var_share_pct": float(cdf["roll_var_share_pct"].mean()),
                    "rmse_gain_quote_pct": float(cdf["rmse_gain_quote_pct"].mean()),
                    "rmse_gain_panama_pct": float(cdf["rmse_gain_panama_pct"].mean()),
                    "max_identity_rel_err": float(max_cell_err),
                }
            )
    return pd.DataFrame(rows)


def compute_economic_value(
    preds: pd.DataFrame,
    daily_returns: pd.DataFrame,
    protocol_name: str,
    target_ann_vol: float = 0.10,
    max_leverage: float = 5.0,
) -> pd.DataFrame:
    """Evaluate illusory active-quote Sharpe vs actual tradable Panama Sharpe.

    Constructs strictly causal, volatility-targeted daily overlapping 1/q tranche
    portfolios across all 17 markets using identical positions L_{i,t-1}, evaluated on:
      - Illusory paper returns: (P_{i,t} - P_{i,t-1}) / P_{i,t-1}
      - Actual tradable returns: r^pan_{i,t} / P_{i,t-1} (gross, net 2 bps, net 5 bps)
    Evaluates BOTH models trained on `active_quote` (deployment distortion) and
    models trained on `panama` (clean training benchmark).
    """
    daily_vol_target = target_ann_vol / np.sqrt(252.0)
    dr = daily_returns.sort_values(["asset", "date"]).copy()
    dr["prev_price"] = dr.groupby("asset")["PRICE"].shift(1)
    dr["prev_sigma"] = dr.groupby("asset")["sigma"].shift(1)
    dr["ret_pan"] = dr["r_pan"] / dr["prev_price"]
    dr["ret_quote"] = dr["r_quote"] / dr["prev_price"]
    dr["pct_sigma_prev"] = dr["prev_sigma"] / dr["prev_price"]

    rows: list[dict[str, object]] = []
    for trained_conv in ("active_quote", "panama"):
        sub_c = preds[preds["convention"] == trained_conv].copy()
        test_years = sorted(sub_c["year"].unique())
        for q in HORIZONS:
            sub_q = sub_c[sub_c["horizon"] == q].copy()
            for m in MODELS:
                if m == "persistence":
                    continue
                sig_df = sub_q[["asset", "date", "scale", m]].copy()
                sig_df["signal"] = np.clip(sig_df[m] / sig_df["scale"], -1.0, 1.0)
                # Merge onto full daily calendar per asset to form causal overlapping 1/q tranches
                merged = dr.merge(sig_df[["asset", "date", "signal"]], on=["asset", "date"], how="left")
                merged["signal_filled"] = merged["signal"].fillna(0.0)
                # Position active on day tau is average of signals from tau-1 .. tau-q (strictly causal)
                merged["tranche_sig"] = merged.groupby("asset")["signal_filled"].transform(
                    lambda s: s.shift(1).rolling(q, min_periods=1).mean()
                )
                merged["lev"] = np.clip(
                    (daily_vol_target / merged["pct_sigma_prev"]) * merged["tranche_sig"],
                    -max_leverage,
                    max_leverage,
                ).fillna(0.0)
                merged["prev_lev"] = merged.groupby("asset")["lev"].shift(1).fillna(0.0)
                # One-way turnover = daily rebalance + 2 * |lev| on roll days (close old + open new)
                merged["rebal_to"] = (merged["lev"] - merged["prev_lev"]).abs()
                merged["roll_to"] = np.where(merged["rolled_today"], 2.0 * merged["lev"].abs(), 0.0)
                merged["total_to"] = merged["rebal_to"] + merged["roll_to"]

                eval_df = merged[
                    merged["date"].dt.year.isin(test_years)
                    & merged["ret_pan"].notna()
                    & merged["ret_quote"].notna()
                ].copy()
                eval_df["pnl_quote"] = eval_df["lev"] * eval_df["ret_quote"]
                eval_df["pnl_pan_gross"] = eval_df["lev"] * eval_df["ret_pan"]
                eval_df["pnl_pan_net2"] = eval_df["pnl_pan_gross"] - 2e-4 * eval_df["total_to"]
                eval_df["pnl_pan_net5"] = eval_df["pnl_pan_gross"] - 5e-4 * eval_df["total_to"]

                port = eval_df.groupby("date", sort=True)[
                    ["pnl_quote", "pnl_pan_gross", "pnl_pan_net2", "pnl_pan_net5", "total_to", "rebal_to", "roll_to"]
                ].mean()

                def _stats(s: pd.Series) -> tuple[float, float, float]:
                    arr = s.to_numpy(dtype=float)
                    mu = float(np.mean(arr))
                    sd = float(np.std(arr, ddof=1))
                    ann_ret = 252.0 * mu * 100.0
                    ann_vol = np.sqrt(252.0) * sd * 100.0
                    sharpe = float(np.sqrt(252.0) * mu / sd) if sd > 1e-12 else 0.0
                    return ann_ret, ann_vol, sharpe

                ret_q, vol_q, sh_q = _stats(port["pnl_quote"])
                ret_g, vol_g, sh_g = _stats(port["pnl_pan_gross"])
                ret_2, _, sh_2 = _stats(port["pnl_pan_net2"])
                ret_5, _, sh_5 = _stats(port["pnl_pan_net5"])
                rows.append(
                    {
                        "protocol": protocol_name,
                        "trained_convention": trained_conv,
                        "horizon": int(q),
                        "model": m,
                        "days": int(len(port)),
                        "illusory_quote_ann_ret_pct": ret_q,
                        "illusory_quote_ann_vol_pct": vol_q,
                        "illusory_quote_sharpe": sh_q,
                        "tradable_gross_ann_ret_pct": ret_g,
                        "tradable_gross_ann_vol_pct": vol_g,
                        "tradable_gross_sharpe": sh_g,
                        "tradable_net2bp_ann_ret_pct": ret_2,
                        "tradable_net2bp_sharpe": sh_2,
                        "tradable_net5bp_ann_ret_pct": ret_5,
                        "tradable_net5bp_sharpe": sh_5,
                        "sharpe_illusion_gap": sh_q - sh_g,
                        "daily_turnover_pct": float(100.0 * port["total_to"].mean()),
                        "roll_turnover_pct": float(100.0 * port["roll_to"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def compute_yearly_rolling_stability(rolling_preds: pd.DataFrame) -> pd.DataFrame:
    """Year-by-year 2016-2023 RMSE gain stability across conventions and models."""
    rows: list[dict[str, object]] = []
    for (year, conv), g in rolling_preds.groupby(["year", "convention"], sort=True):
        sq = g[["asset", "horizon"]].copy()
        for m in MODELS:
            sq[m] = (g["actual"].to_numpy() - g[m].to_numpy()) ** 2
        cells = sq.groupby(["asset", "horizon"])[list(MODELS)].mean()
        for m in MODELS:
            valid = (cells[m] > 0.0) & (cells["persistence"] > 0.0)
            gain = float(-100.0 * np.expm1(0.5 * np.log(cells.loc[valid, m] / cells.loc[valid, "persistence"]).mean()))
            rows.append(
                {
                    "year": int(year),
                    "convention": conv,
                    "model": m,
                    "cells": int(valid.sum()),
                    "observations": int(len(g)),
                    "gain_vs_persistence_pct": gain,
                }
            )
    return pd.DataFrame(rows)


def run_study(
    data_dir: Path,
    results_root: Path,
    draws: int = 4999,
    mlp_steps_core: int = 120,
    mlp_steps_rolling: int = 80,
) -> None:
    """Execute full multi-convention, multi-model benchmark distortion pipeline."""
    t0 = time.perf_counter()
    out_dir = results_root / "benchmark_distortion"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Exact 17 eligible markets from the archived study
    archived = pd.read_csv(results_root / "dated.csv.gz", usecols=["asset"])
    admitted = sorted(archived["asset"].unique().tolist())
    manifest = json.loads((data_dir / "manifest.json").read_text())
    file_map = {r["asset"]: data_dir / r["file"] for r in manifest["instruments"]}

    print(f"Building 4-convention panel for {len(admitted)} eligible markets...", flush=True)
    panel_parts: list[pd.DataFrame] = []
    daily_parts: list[pd.DataFrame] = []
    for asset in admitted:
        p_df, d_df = build_asset_panel(file_map[asset], asset)
        panel_parts.append(p_df)
        daily_parts.append(d_df)

    panel = pd.concat(panel_parts, ignore_index=True)
    daily_returns = pd.concat(daily_parts, ignore_index=True)
    identities = verify_target_identities(panel)
    print(f"Identity checks passed: {json.dumps(identities)}", flush=True)

    # 1. Core 2021-2023 protocol (exact split alignment with archived study)
    print("Running Core 2021-2023 protocol (8 models x 4 conventions x 3 horizons)...", flush=True)
    core_preds = run_split_fits(
        panel,
        train_end_year=2019,
        val_year=2020,
        test_years=CORE_YEARS,
        protocol_name="core_2021_2023",
        mlp_steps=mlp_steps_core,
    )
    core_preds.to_csv(
        out_dir / "core_2021_2023_predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )

    # 2. Rolling 2016-2023 expanding-window protocol (8 annual refits)
    print("Running Rolling 2016-2023 expanding-window protocol (8 annual refits)...", flush=True)
    rolling_parts: list[pd.DataFrame] = []
    for test_year in ROLLING_YEARS:
        part = run_split_fits(
            panel,
            train_end_year=test_year - 2,
            val_year=test_year - 1,
            test_years=(test_year,),
            protocol_name="rolling_2016_2023",
            mlp_steps=mlp_steps_rolling,
        )
        rolling_parts.append(part)
        print(f"  Completed rolling test year {test_year} ({len(part):,} rows)", flush=True)
    rolling_preds = pd.concat(rolling_parts, ignore_index=True)
    rolling_preds.to_csv(
        out_dir / "rolling_2016_2023_predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )

    # 3. Econometric scoring on full available support AND strict 4-convention common support
    print("Scoring econometric suites (Bootstrap CIs, CW, HLN-DM, Hansen MCS, Rank Reversals)...", flush=True)
    all_gains: list[pd.DataFrame] = []
    all_lb: list[pd.DataFrame] = []
    all_hz: list[pd.DataFrame] = []
    all_mcs: list[pd.DataFrame] = []
    all_cw: list[pd.DataFrame] = []
    all_hln: list[pd.DataFrame] = []
    all_rank_sum: list[pd.DataFrame] = []
    all_rank_flips: list[pd.DataFrame] = []

    for proto_name, df_p, yrs in (
        ("core_2021_2023", core_preds, CORE_YEARS),
        ("rolling_2016_2023", rolling_preds, ROLLING_YEARS),
    ):
        common_mask = (
            df_p["active_quote"].notna()
            & df_p["fixed_contract"].notna()
            & df_p["panama"].notna()
            & df_p["ratio"].notna()
        )
        for sup_label, sup_df in (("full_support", df_p), ("common_support", df_p.loc[common_mask].copy())):
            res = compute_econometric_suite(
                sup_df,
                years=yrs,
                protocol_name=proto_name,
                support_label=sup_label,
                draws=draws,
            )
            all_gains.append(res["gains"])
            all_lb.append(res["leaderboard"])
            all_hz.append(res["horizon_gains"])
            all_mcs.append(res["mcs"])
            all_cw.append(res["clark_west"])
            all_hln.append(res["hln_dm"])
            all_rank_sum.append(res["rank_summary"])
            if not res["rank_flips"].empty:
                all_rank_flips.append(res["rank_flips"])

    pd.concat(all_gains, ignore_index=True).to_csv(out_dir / "bootstrap_gains.csv", index=False)
    lb_df = pd.concat(all_lb, ignore_index=True)
    lb_df.to_csv(out_dir / "leaderboard.csv", index=False)
    pd.concat(all_hz, ignore_index=True).to_csv(out_dir / "horizon_gains.csv", index=False)
    pd.concat(all_mcs, ignore_index=True).to_csv(out_dir / "mcs_results.csv", index=False)
    pd.concat(all_cw, ignore_index=True).to_csv(out_dir / "clark_west_results.csv", index=False)
    pd.concat(all_hln, ignore_index=True).to_csv(out_dir / "hln_dm_results.csv", index=False)
    rank_sum_df = pd.concat(all_rank_sum, ignore_index=True)
    rank_sum_df.to_csv(out_dir / "rank_reversal_summary.csv", index=False)
    rank_flips_df = pd.concat(all_rank_flips, ignore_index=True) if all_rank_flips else pd.DataFrame()
    rank_flips_df.to_csv(out_dir / "rank_reversal_flips.csv", index=False)

    # 4. Exact MSE-bias decomposition (Proposition 1)
    decomp_df = pd.concat(
        [
            compute_exact_mse_decomposition(core_preds, "core_2021_2023"),
            compute_exact_mse_decomposition(rolling_preds, "rolling_2016_2023"),
        ],
        ignore_index=True,
    )
    decomp_df.to_csv(out_dir / "mse_bias_decomposition.csv", index=False)

    # 5. Economic-value / tradable Sharpe contrast
    econ_df = pd.concat(
        [
            compute_economic_value(core_preds, daily_returns, "core_2021_2023"),
            compute_economic_value(rolling_preds, daily_returns, "rolling_2016_2023"),
        ],
        ignore_index=True,
    )
    econ_df.to_csv(out_dir / "economic_value.csv", index=False)

    # 6. Yearly 2016-2023 rolling stability
    yearly_df = compute_yearly_rolling_stability(rolling_preds)
    yearly_df.to_csv(out_dir / "rolling_yearly_stability.csv", index=False)

    # 7. Save compact audit metadata JSON
    metadata = {
        "admitted_markets": admitted,
        "n_markets": len(admitted),
        "conventions": list(CONVENTIONS),
        "models": list(MODELS),
        "horizons": list(HORIZONS),
        "draws": int(draws),
        "identities": identities,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print("\n=== HEADLINE LEADERBOARD (core_2021_2023, full_support, block=22, vs persistence) ===")
    view = lb_df[(lb_df["protocol"] == "core_2021_2023") & (lb_df["support"] == "full_support")]
    print(
        view[
            ["convention", "rmse_rank", "model", "gain_pct", "ci_low_pct", "ci_high_pct", "mcs_p_value", "in_mcs_90"]
        ]
        .sort_values(["convention", "rmse_rank"])
        .round(4)
        .to_string(index=False)
    )
    print("\n=== RANK REVERSAL SUMMARY (full_support) ===")
    print(
        rank_sum_df[rank_sum_df["support"] == "full_support"][
            ["protocol", "convention", "kendall_tau", "spearman_rho", "pairwise_flips", "pairwise_comparisons", "top1_reference", "top1_convention"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"\nFinished in {time.perf_counter() - t0:.1f}s -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--draws", type=int, default=4999)
    parser.add_argument("--mlp-steps-core", type=int, default=120)
    parser.add_argument("--mlp-steps-rolling", type=int, default=80)
    args = parser.parse_args()
    run_study(
        args.data,
        args.results,
        draws=args.draws,
        mlp_steps_core=args.mlp_steps_core,
        mlp_steps_rolling=args.mlp_steps_rolling,
    )


if __name__ == "__main__":
    main()
