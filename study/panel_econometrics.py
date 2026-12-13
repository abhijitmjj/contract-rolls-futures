"""Econometric forecast comparison and rank-reversal tools for futures panels.

Implements self-contained, deterministic statistical tests matching the study's
block-bootstrap and HAC design:
1. Synchronized circular block bootstrap for equal-cell geometric mean RMSE gains.
2. Clark-West (2007) nested MSPE-adjusted test with segment-respecting Bartlett HAC.
3. Harvey-Leybourne-Newbold (1997) finite-sample adjusted Diebold-Mariano test.
4. Hansen, Lunde & Nason (2011) Model Confidence Set (T_max circular block bootstrap).
5. Leaderboard rank-correlation (Kendall tau, Spearman rho) and pairwise flip audit.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, norm, spearmanr, t as student_t


def holm_adjust(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down family-wise error adjustment."""
    values = np.asarray(p_values, dtype=float)
    valid = np.flatnonzero(np.isfinite(values))
    out = np.full(len(values), np.nan, dtype=float)
    if not len(valid):
        return out
    order = valid[np.argsort(values[valid], kind="stable")]
    m = len(order)
    scaled = values[order] * np.arange(m, 0, -1, dtype=float)
    out[order] = np.minimum(1.0, np.maximum.accumulate(scaled))
    return out


def contiguous_segments(
    dates: Sequence[pd.Timestamp] | pd.Series | pd.Index,
    groups: Sequence[int] | np.ndarray | pd.Series | None = None,
    max_gap_days: int = 7,
) -> list[np.ndarray]:
    """Partition chronologically sorted dates into contiguous segments."""
    ts = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    if len(ts) == 0:
        return []
    cut = ts.diff().dt.days.fillna(0).gt(max_gap_days).to_numpy(copy=True)
    if groups is not None:
        grp_arr = np.asarray(groups)
        cut[1:] |= grp_arr[1:] != grp_arr[:-1]
    return [seg for seg in np.split(np.arange(len(ts)), np.flatnonzero(cut)) if len(seg)]


def segment_hac_variance_of_mean(
    series: np.ndarray,
    bandwidth: int,
    segments: Sequence[np.ndarray] | None = None,
) -> float:
    """Bartlett-kernel HAC variance of the sample mean without crossing breaks."""
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n < 2:
        return float("nan")
    parts = [np.arange(n)] if segments is None else list(segments)
    bw = max(int(bandwidth), 1)
    total = 0.0
    for idx in parts:
        seg = x[idx]
        if len(seg) == 0:
            continue
        v = seg - np.mean(seg)
        total += float(v @ v)
        max_lag = min(len(v), bw)
        for lag in range(1, max_lag):
            weight = 1.0 - lag / bw
            total += 2.0 * weight * float(v[lag:] @ v[:-lag])
    return max(total, 0.0) / (n * n)


def circular_block_weights(
    n: int,
    block_len: int,
    draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw integer circular block bootstrap observation weights of shape (draws, n)."""
    length = min(max(int(block_len), 1), n)
    blocks, remain = divmod(n, length)
    weights = np.zeros((draws, n), dtype=np.float64)
    row_idx = np.arange(draws)[:, None]
    for span, count in ((length, blocks), (remain, 1 if remain else 0)):
        if not count:
            continue
        starts = rng.integers(0, n, size=(draws, count))
        for j in range(span):
            np.add.at(weights, (row_idx, (starts + j) % n), 1.0)
    return weights


def _circular_block_boot_means(
    matrix: np.ndarray,
    segments: Sequence[np.ndarray],
    block_len: int,
    draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synchronized circular block bootstrap means across columns of `matrix` (T x M)."""
    n, m = matrix.shape
    total = np.zeros((draws, m), dtype=np.float64)
    for idx in segments:
        part = matrix[idx]
        seg_n = len(part)
        if seg_n == 0:
            continue
        length = min(max(int(block_len), 1), seg_n)
        full, rest = divmod(seg_n, length)
        doubled = np.concatenate([part, part], axis=0)
        prefix = np.vstack([np.zeros((1, m), dtype=np.float64), np.cumsum(doubled, axis=0)])
        starts_all = np.arange(seg_n)
        whole = prefix[starts_all + length] - prefix[starts_all]
        if full:
            chosen = rng.integers(0, seg_n, size=(draws, full))
            total += whole[chosen].sum(axis=1)
        if rest:
            tail = prefix[starts_all + rest] - prefix[starts_all]
            chosen_tail = rng.integers(0, seg_n, size=draws)
            total += tail[chosen_tail]
    return total / n


def clark_west_from_series(
    cw_daily: np.ndarray,
    horizon: int,
    segments: Sequence[np.ndarray] | None = None,
    bandwidth: int | None = None,
) -> dict[str, float]:
    """One-sided Clark-West (2007) MSPE-adjusted test from a daily CW differential."""
    x = np.asarray(cw_daily, dtype=float)
    n = len(x)
    mean_cw = float(np.mean(x))
    bw = max(int(horizon), 1) if bandwidth is None else max(int(bandwidth), 1)
    var_mean = segment_hac_variance_of_mean(x, bandwidth=bw, segments=segments)
    se = float(np.sqrt(var_mean))
    if not np.isfinite(se) or se <= 0.0:
        stat = 0.0 if abs(mean_cw) <= 1e-15 else float(np.sign(mean_cw) * np.inf)
    else:
        stat = mean_cw / se
    p_one = float(norm.sf(stat)) if np.isfinite(stat) else (0.0 if stat > 0 else 1.0)
    return {
        "days": float(n),
        "bandwidth": float(bw),
        "cw_mean": mean_cw,
        "cw_se": se,
        "cw_stat": float(stat),
        "p_one_sided": p_one,
    }


def hln_dm_from_diff(
    loss_diff_daily: np.ndarray,
    horizon: int,
    segments: Sequence[np.ndarray] | None = None,
    bandwidth: int | None = None,
) -> dict[str, float]:
    """Harvey-Leybourne-Newbold (1997) finite-sample adjusted Diebold-Mariano test.

    `loss_diff_daily = loss_base - loss_focal` (positive favors focal model).
    """
    d = np.asarray(loss_diff_daily, dtype=float)
    n = len(d)
    mean_d = float(np.mean(d))
    bw = max(int(horizon), 1) if bandwidth is None else max(int(bandwidth), 1)
    var_mean = segment_hac_variance_of_mean(d, bandwidth=bw, segments=segments)
    se = float(np.sqrt(var_mean))
    if not np.isfinite(se) or se <= 0.0:
        dm_stat = 0.0 if abs(mean_d) <= 1e-15 else float(np.sign(mean_d) * np.inf)
    else:
        dm_stat = mean_d / se
    h = max(int(horizon), 1)
    hln_factor_sq = (n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n) / n
    hln_factor = float(np.sqrt(max(hln_factor_sq, 1e-12)))
    hln_stat = dm_stat * hln_factor
    p_two = (
        float(2.0 * student_t.sf(abs(hln_stat), df=max(n - 1, 1)))
        if np.isfinite(hln_stat)
        else 0.0
    )
    return {
        "days": float(n),
        "bandwidth": float(bw),
        "mean_diff": mean_d,
        "se_hac": se,
        "dm_stat": float(dm_stat),
        "hln_stat": float(hln_stat),
        "p_two_sided": p_two,
    }


def model_confidence_set(
    loss_matrix: np.ndarray,
    model_names: Sequence[str],
    block_len: int,
    draws: int = 4999,
    seed: int = 202604,
    segments: Sequence[np.ndarray] | None = None,
) -> pd.DataFrame:
    """Hansen, Lunde & Nason (2011) Model Confidence Set via T_max block bootstrap."""
    losses = np.asarray(loss_matrix, dtype=float)
    n, m = losses.shape
    if m != len(model_names):
        raise ValueError("loss_matrix columns must match model_names length")
    parts = [np.arange(n)] if segments is None else list(segments)
    rng = np.random.default_rng(seed)
    boot_means = _circular_block_boot_means(losses, parts, block_len, draws, rng)
    obs_means = losses.mean(axis=0)

    active = list(range(m))
    eliminated_order: list[int] = []
    mcs_pvals = np.ones(m, dtype=float)
    running_max_p = 0.0

    while len(active) > 1:
        sub_obs = obs_means[active]
        sub_boot = boot_means[:, active]
        d_obs = sub_obs - sub_obs.mean()
        d_boot = sub_boot - sub_boot.mean(axis=1, keepdims=True)
        centered = d_boot - d_obs[None, :]
        se = centered.std(axis=0, ddof=1)
        se = np.where(se > 1e-15, se, np.inf)
        t_obs = d_obs / se
        t_max_obs = float(np.max(t_obs))
        t_boot = centered / se[None, :]
        t_max_boot = np.max(t_boot, axis=1)
        p_step = float((1 + np.count_nonzero(t_max_boot >= t_max_obs)) / (1 + draws))
        running_max_p = max(running_max_p, p_step)
        worst_local = int(np.argmax(t_obs))
        worst_idx = active.pop(worst_local)
        mcs_pvals[worst_idx] = running_max_p
        eliminated_order.append(worst_idx)

    survivor = active[0]
    mcs_pvals[survivor] = 1.0
    eliminated_order.append(survivor)

    rank_map = {idx: m - pos for pos, idx in enumerate(eliminated_order)}
    rows = []
    for i, name in enumerate(model_names):
        rows.append(
            {
                "model": name,
                "mean_norm_loss": float(obs_means[i]),
                "mcs_rank": int(rank_map[i]),
                "mcs_p_value": float(mcs_pvals[i]),
                "in_mcs_90": bool(mcs_pvals[i] >= 0.10),
                "in_mcs_95": bool(mcs_pvals[i] >= 0.05),
            }
        )
    return pd.DataFrame(rows).sort_values("mcs_rank").reset_index(drop=True)


def equal_cell_bootstrap_gains(
    df: pd.DataFrame,
    models: Sequence[str],
    comparators: Sequence[str],
    years: Sequence[int],
    block_lengths: Sequence[int] = (22, 44),
    draws: int = 4999,
    seed_base: int = 31415,
) -> pd.DataFrame:
    """Equal-cell geometric mean RMSE gains with synchronized circular block bootstrap."""
    all_models = list(dict.fromkeys([*models, *comparators]))
    sq = df[["asset", "year", "horizon", "date"]].copy()
    for m in all_models:
        sq[m] = (df["actual"].to_numpy() - df[m].to_numpy()) ** 2

    cells = sq.groupby(["asset", "year", "horizon"])[all_models].mean().reset_index()

    records: list[dict[str, object]] = []
    for length in block_lengths:
        rng = np.random.default_rng(seed_base + int(length))
        orig_parts: list[np.ndarray] = []
        boot_parts: list[np.ndarray] = []
        cell_keys: list[tuple[str, int, int]] = []

        for year in years:
            sub = sq[sq["year"] == year]
            if sub.empty:
                continue
            piv = (
                sub.pivot(index="date", columns=["asset", "horizon"], values=all_models)
                .sort_index(axis=0)
                .sort_index(axis=1, level=[1, 2, 0])
            )
            keys = sorted(
                set(zip(piv.columns.get_level_values(1), piv.columns.get_level_values(2)))
            )
            order = pd.MultiIndex.from_tuples(
                [(m, a, q) for a, q in keys for m in all_models]
            )
            arr = np.nan_to_num(piv.reindex(columns=order).to_numpy(), nan=0.0)
            n_cells = len(keys)
            cell_keys.extend([(a, int(q), int(year)) for a, q in keys])
            orig_parts.append(arr.sum(axis=0).reshape(n_cells, len(all_models)))
            w = circular_block_weights(len(arr), length, draws, rng)
            boot_parts.append((w @ arr).reshape(draws, n_cells, len(all_models)))

        orig = np.concatenate(orig_parts, axis=0)
        boot = np.concatenate(boot_parts, axis=1)
        key_df = pd.DataFrame(cell_keys, columns=["asset", "horizon", "year"])

        for focal in models:
            i = all_models.index(focal)
            for ref in comparators:
                j = all_models.index(ref)
                if focal == ref:
                    records.append(
                        {
                            "model": focal,
                            "comparator": ref,
                            "block": int(length),
                            "draws": int(draws),
                            "valid_draws": int(draws),
                            "observations": int(len(df)),
                            "cells": int(len(cell_keys)),
                            "gain_pct": 0.0,
                            "ci_low_pct": 0.0,
                            "ci_high_pct": 0.0,
                            "cell_wins": 0,
                            "market_wins": 0,
                            "year_wins": 0,
                        }
                    )
                    continue
                valid_orig = (orig[:, i] > 0.0) & (orig[:, j] > 0.0)
                dirs = 0.5 * np.log(orig[valid_orig, i] / orig[valid_orig, j])
                gain = float(-100.0 * np.expm1(dirs.mean()))
                supported = (boot[:, valid_orig, i] > 0.0).all(axis=1) & (
                    boot[:, valid_orig, j] > 0.0
                ).all(axis=1)
                replicates = -100.0 * np.expm1(
                    0.5
                    * np.log(
                        boot[supported][:, valid_orig, i]
                        / boot[supported][:, valid_orig, j]
                    ).mean(axis=1)
                )
                lo, hi = np.quantile(replicates, [0.025, 0.975])
                win_df = key_df.loc[valid_orig].copy()
                win_df["log_ratio"] = dirs
                market_wins = int((win_df.groupby("asset")["log_ratio"].mean() < 0.0).sum())
                year_wins = int((win_df.groupby("year")["log_ratio"].mean() < 0.0).sum())
                records.append(
                    {
                        "model": focal,
                        "comparator": ref,
                        "block": int(length),
                        "draws": int(draws),
                        "valid_draws": int(supported.sum()),
                        "observations": int(len(df)),
                        "cells": int(valid_orig.sum()),
                        "gain_pct": gain,
                        "ci_low_pct": float(lo),
                        "ci_high_pct": float(hi),
                        "cell_wins": int((dirs < 0.0).sum()),
                        "market_wins": market_wins,
                        "year_wins": year_wins,
                    }
                )
    return pd.DataFrame(records)


def rank_reversal_audit(
    leaderboard: pd.DataFrame,
    reference_convention: str = "active_quote",
    metric_col: str = "gain_pct",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare model rankings across rollover conventions against `reference_convention`.

    Returns:
      summary_df: Kendall tau, Spearman rho, number and fraction of pairwise inversions,
                  and top-1 / top-3 flips for each convention vs reference.
      flips_df:   Explicit list of every model pair (A, B) whose ordering reverses
                  between `reference_convention` and each target convention.
    """
    piv = leaderboard.pivot(index="model", columns="convention", values=metric_col)
    models = list(piv.index)
    ref_vals = piv[reference_convention]
    # Rank 1 = highest gain_pct (lowest RMSE)
    ref_ranks = ref_vals.rank(ascending=False, method="average")

    summary_rows: list[dict[str, object]] = []
    flip_rows: list[dict[str, object]] = []

    for conv in piv.columns:
        vals = piv[conv]
        ranks = vals.rank(ascending=False, method="average")
        tau_res = kendalltau(ref_vals.to_numpy(), vals.to_numpy())
        rho_res = spearmanr(ref_vals.to_numpy(), vals.to_numpy())

        n_pairs = 0
        n_flips = 0
        for idx_a in range(len(models)):
            for idx_b in range(idx_a + 1, len(models)):
                ma, mb = models[idx_a], models[idx_b]
                d_ref = float(ref_vals.loc[ma] - ref_vals.loc[mb])
                d_conv = float(vals.loc[ma] - vals.loc[mb])
                if abs(d_ref) < 1e-12 or abs(d_conv) < 1e-12:
                    continue
                n_pairs += 1
                if d_ref * d_conv < 0.0:
                    n_flips += 1
                    winner_ref, loser_ref = (ma, mb) if d_ref > 0 else (mb, ma)
                    flip_rows.append(
                        {
                            "reference": reference_convention,
                            "convention": conv,
                            "winner_on_reference": winner_ref,
                            "winner_on_convention": loser_ref,
                            "gap_on_reference_pct": abs(d_ref),
                            "gap_on_convention_pct": abs(d_conv),
                            "rank_winner_ref_on_ref": float(ref_ranks.loc[winner_ref]),
                            "rank_winner_ref_on_conv": float(ranks.loc[winner_ref]),
                            "rank_winner_conv_on_ref": float(ref_ranks.loc[loser_ref]),
                            "rank_winner_conv_on_conv": float(ranks.loc[loser_ref]),
                        }
                    )

        ref_top1 = str(ref_vals.idxmax())
        conv_top1 = str(vals.idxmax())
        ref_top3 = set(ref_vals.nlargest(3).index)
        conv_top3 = set(vals.nlargest(3).index)
        summary_rows.append(
            {
                "reference": reference_convention,
                "convention": conv,
                "n_models": int(len(models)),
                "kendall_tau": float(tau_res.statistic),
                "kendall_p": float(tau_res.pvalue),
                "spearman_rho": float(rho_res.statistic),
                "spearman_p": float(rho_res.pvalue),
                "pairwise_comparisons": int(n_pairs),
                "pairwise_flips": int(n_flips),
                "pairwise_flip_rate_pct": float(100.0 * n_flips / n_pairs) if n_pairs else 0.0,
                "top1_reference": ref_top1,
                "top1_convention": conv_top1,
                "top1_flipped": bool(ref_top1 != conv_top1),
                "top3_overlap": int(len(ref_top3 & conv_top3)),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(flip_rows)
