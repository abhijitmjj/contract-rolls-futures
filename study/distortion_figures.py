"""Generate publication-grade vector PDF figures for the benchmark distortion study.

Matches the exact visual language of roll_figures.py (color palette, typography,
7.05-inch journal width, deterministic PDF metadata, frameless axes).
Produces:
  1. paper/convention_leaderboard.pdf
  2. paper/mse_bias_decomposition.pdf
  3. paper/rolling_stability.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "#205C80"
TEAL = "#167D73"
GOLD = "#A6522B"
PLUM = "#7A3E65"
INK = "#21343D"
MUTED = "#586975"
GRID = "#DDE4E7"
PDF_META = {"CreationDate": None, "ModDate": None}

MODEL_LABELS = {
    "roll_rule": "Roll-jump rule",
    "mlp_curve": "MLP (curve + roll)",
    "rff_curve": "RFF kernel (curve + roll)",
    "curve_ridge": "Curve Ridge (curve + roll)",
    "persistence": "Persistence (zero)",
    "rff_price": "RFF kernel (price-only)",
    "ar_ridge": "AR Ridge (price-only)",
    "mlp_price": "MLP (price-only)",
}

CONV_LABELS = {
    "active_quote": "Active\nquote",
    "fixed_contract": "Fixed\ncontract",
    "panama": "Panama\nadd.",
    "ratio": "Ratio\nmult.",
}


def initialize() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.6,
            "axes.labelsize": 8.6,
            "axes.titleweight": "bold",
            "axes.titlesize": 9.5,
            "axes.labelcolor": INK,
            "axes.edgecolor": GRID,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
            "savefig.facecolor": "white",
        }
    )


def draw_convention_leaderboard(res_dir: Path, out_dir: Path) -> None:
    """Two-panel figure: (A) RMSE gains & 95% CIs by convention, (B) rank-reversal slopegraph."""
    lb = pd.read_csv(res_dir / "leaderboard.csv")
    sub = lb[(lb["protocol"] == "core_2021_2023") & (lb["support"] == "full_support")].copy()

    aq = sub[sub["convention"] == "active_quote"].sort_values("gain_pct", ascending=False)
    order = aq["model"].tolist()
    y_pos = np.arange(len(order))[::-1]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.05, 3.85), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.subplots_adjust(left=0.25, right=0.985, top=0.76, bottom=0.16, wspace=0.20)

    # Panel A: active_quote vs roll-free conventions
    ax_a.axvline(0.0, color=MUTED, lw=1.05, zorder=1)
    ax_a.grid(axis="x", color=GRID, lw=0.55)
    conv_styles = [
        ("active_quote", GOLD, "o", 0.20, "Active quote (unadjusted)"),
        ("fixed_contract", BLUE, "s", 0.00, "Fixed origin contract"),
        ("panama", TEAL, "^", -0.20, "Panama additive (ratio overlays)"),
    ]
    for conv, color, marker, offset, _ in conv_styles:
        csub = sub[sub["convention"] == conv].set_index("model")
        for y, m in zip(y_pos, order):
            row = csub.loc[m]
            est = float(row["gain_pct"])
            lo = float(row["ci_low_pct"])
            hi = float(row["ci_high_pct"])
            in_mcs = bool(row["in_mcs_90"])
            ax_a.plot([lo, hi], [y + offset, y + offset], color=color, lw=1.35, solid_capstyle="round", zorder=2)
            mfc = color if in_mcs else "white"
            ax_a.plot(
                est,
                y + offset,
                marker=marker,
                color=color,
                markerfacecolor=mfc,
                markeredgewidth=1.2,
                markersize=4.7,
                zorder=3,
            )

    handles_a = [
        Line2D([0], [0], color=GOLD, marker="o", lw=1.4, markersize=4.7, label="Active quote (unadjusted)"),
        Line2D([0], [0], color=TEAL, marker="^", lw=1.4, markersize=4.7, label="Panama add. (ratio overlays)"),
        Line2D([0], [0], color=BLUE, marker="s", lw=1.4, markersize=4.7, label="Fixed origin contract"),
        Line2D([0], [0], color=INK, marker="o", markerfacecolor="white", linestyle="none",
               markeredgewidth=1.2, markersize=4.7, label="Open = outside 90% MCS"),
    ]
    ax_a.set_yticks(y_pos, [MODEL_LABELS[m] for m in order])
    ax_a.tick_params(axis="y", pad=6, labelsize=8.0)
    ax_a.set_ylim(-0.6, len(order) - 0.4)
    ax_a.set_xlim(-2.65, 2.50)
    ax_a.set_xticks([-2.0, -1.0, 0.0, 1.0, 2.0])
    ax_a.set_xlabel("Geometric RMSE reduction vs. persistence (%)", labelpad=6)
    ax_a.set_title("A   RMSE gain by target convention", loc="left", pad=38)
    ax_a.legend(
        handles=handles_a,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.44, 1.015),
        ncol=2,
        fontsize=7.3,
        columnspacing=1.1,
        handlelength=1.4,
    )

    # Panel B: Rank-reversal slopegraph across all 4 conventions
    convs = ["active_quote", "fixed_contract", "panama", "ratio"]
    x_pos = np.arange(len(convs))
    piv_rank = sub.pivot(index="model", columns="convention", values="rmse_rank").loc[order, convs]

    highlight_colors = {
        "roll_rule": GOLD,
        "mlp_curve": PLUM,
        "curve_ridge": BLUE,
        "persistence": TEAL,
    }
    for m in order:
        ranks = piv_rank.loc[m].to_numpy(dtype=float)
        color = highlight_colors.get(m, "#A5B2BA")
        lw = 1.95 if m in highlight_colors else 1.0
        alpha = 0.95 if m in highlight_colors else 0.55
        zorder = 4 if m in highlight_colors else 2
        ax_b.plot(x_pos, ranks, "-o", color=color, lw=lw, markersize=4.1, alpha=alpha, zorder=zorder)
        if m in highlight_colors:
            short = {
                "roll_rule": "Roll rule",
                "mlp_curve": "MLP curve",
                "curve_ridge": "Curve Ridge",
                "persistence": "Persistence",
            }[m]
            ax_b.text(
                3.12,
                ranks[-1],
                short,
                color=color,
                va="center",
                ha="left",
                fontsize=7.4,
                fontweight="bold",
            )

    ax_b.invert_yaxis()
    ax_b.set_yticks(range(1, len(order) + 1))
    ax_b.set_yticklabels([f"#{r}" for r in range(1, len(order) + 1)], fontsize=7.9)
    ax_b.set_xticks(x_pos, [CONV_LABELS[c] for c in convs], fontsize=7.5)
    ax_b.set_xlim(-0.22, 4.48)
    ax_b.set_ylim(len(order) + 0.45, 0.55)
    ax_b.grid(axis="y", color=GRID, lw=0.55)
    ax_b.set_title("B   Rank inversion", loc="left", pad=38)

    fig.savefig(out_dir / "convention_leaderboard.pdf", metadata=PDF_META)
    plt.close(fig)


def draw_mse_bias_decomposition(res_dir: Path, out_dir: Path) -> None:
    """Two-panel figure: (A) Exact Prop 1 OOS R^2 decomposition, (B) horizon scaling."""
    dec = pd.read_csv(res_dir / "mse_bias_decomposition.csv")
    sub_all = dec[(dec["protocol"] == "core_2021_2023") & (dec["horizon"] == "all")].copy()
    sub_all = sub_all[sub_all["model"] != "persistence"].sort_values("r2_quote_pct", ascending=False)

    order = sub_all["model"].tolist()
    y_pos = np.arange(len(order))[::-1]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.05, 3.55), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.subplots_adjust(left=0.25, right=0.985, top=0.74, bottom=0.17, wspace=0.28)

    # Panel A: Horizontal exact decomposition R^2_quote = R^2_roll_bias + R^2_true_price
    ax_a.axvline(0.0, color=MUTED, lw=1.05, zorder=1)
    ax_a.grid(axis="x", color=GRID, lw=0.55)
    bar_h = 0.34
    for y, (_, row) in zip(y_pos, sub_all.iterrows()):
        rb = float(row["r2_roll_bias_pct"])
        tp = float(row["r2_true_price_pct"])
        net = float(row["r2_quote_pct"])
        ax_a.barh(y + 0.17, rb, height=bar_h, color=GOLD, alpha=0.92, zorder=2)
        ax_a.barh(y - 0.17, tp, height=bar_h, color=TEAL, alpha=0.92, zorder=2)
        ax_a.plot(net, y, marker="D", color=BLUE, markersize=5.0, zorder=4)

    handles_a = [
        Patch(facecolor=GOLD, label=r"Roll-jump bias ($2\,\mathbb{E}[\hat{y}R]/\mathrm{MSE}_0$)"),
        Patch(facecolor=TEAL, label=r"True price gain ($\Delta\mathrm{MSE}_{\mathrm{free}}/\mathrm{MSE}_0$)"),
        Line2D([0], [0], color=BLUE, marker="D", linestyle="none", markersize=5.0, label=r"Net active-quote $R^2_{\mathrm{OOS}}$"),
    ]
    ax_a.set_yticks(y_pos, [MODEL_LABELS[m] for m in order])
    ax_a.tick_params(axis="y", pad=6, labelsize=7.9)
    ax_a.set_ylim(-0.6, len(order) - 0.4)
    ax_a.set_xlim(-4.2, 7.2)
    ax_a.set_xticks([-4, -2, 0, 2, 4, 6])
    ax_a.set_xlabel("Share of active-quote persistence MSE (%)", labelpad=6)
    ax_a.set_title("A   Active-quote MSE decomposition", loc="left", pad=42)
    ax_a.legend(
        handles=handles_a,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.44, 1.015),
        ncol=2,
        fontsize=7.2,
        columnspacing=0.9,
        handlelength=1.2,
    )

    # Panel B: Horizon scaling (h = 1, 5, 22) for the 4 roll/curve-aware models
    hz_models = ["roll_rule", "curve_ridge", "rff_curve", "mlp_curve"]
    hz_labels = ["Roll\nrule", "Curve\nRidge", "RFF\ncurve", "MLP\ncurve"]
    sub_h = dec[
        (dec["protocol"] == "core_2021_2023")
        & (dec["horizon"].isin(["1", "5", "22"]))
        & (dec["model"].isin(hz_models))
    ].copy()
    sub_h["h_int"] = sub_h["horizon"].astype(int)

    x_base = np.arange(len(hz_models))
    width = 0.24
    h_colors = {1: "#9DC3D4", 5: BLUE, 22: GOLD}
    ax_b.axhline(0.0, color=MUTED, lw=1.0, zorder=1)
    ax_b.grid(axis="y", color=GRID, lw=0.55)

    for idx_h, q in enumerate((1, 5, 22)):
        offset = (idx_h - 1) * width
        part = sub_h[sub_h["h_int"] == q].set_index("model").loc[hz_models]
        vals_bias = part["r2_roll_bias_pct"].to_numpy(dtype=float)
        vals_true = part["r2_true_price_pct"].to_numpy(dtype=float)
        ax_b.bar(x_base + offset, vals_bias, width=width * 0.90, color=h_colors[q], zorder=2)
        ax_b.bar(
            x_base + offset,
            vals_true,
            width=width * 0.90,
            color=TEAL,
            alpha=0.88,
            edgecolor="white",
            lw=0.4,
            zorder=3,
        )

    handles_b = [
        Patch(facecolor=h_colors[1], label="h = 1d roll bias"),
        Patch(facecolor=h_colors[5], label="h = 5d roll bias"),
        Patch(facecolor=h_colors[22], label="h = 22d roll bias"),
        Patch(facecolor=TEAL, label="True price gain"),
    ]
    ax_b.set_xticks(x_base, hz_labels, fontsize=7.9)
    ax_b.set_ylim(-9.2, 16.5)
    ax_b.set_yticks([-5, 0, 5, 10, 15])
    ax_b.set_ylabel("OOS R² component (%)", labelpad=4)
    ax_b.set_title("B   Roll bias by horizon", loc="left", pad=42)
    ax_b.legend(
        handles=handles_b,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.06, 1.015),
        ncol=2,
        fontsize=7.2,
        columnspacing=0.8,
        handlelength=1.1,
    )

    fig.savefig(out_dir / "mse_bias_decomposition.pdf", metadata=PDF_META)
    plt.close(fig)


def draw_rolling_stability(res_dir: Path, out_dir: Path) -> None:
    """Two-panel figure: (A) 2016-2023 yearly distortion stability, (B) illusory vs tradable Sharpe."""
    yearly = pd.read_csv(res_dir / "rolling_yearly_stability.csv")
    econ = pd.read_csv(res_dir / "economic_value.csv")

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.05, 3.60), gridspec_kw={"width_ratios": [1.16, 1.0]}
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.71, bottom=0.17, wspace=0.28)

    # Panel A: Yearly 2016-2023 RMSE gain on active_quote vs panama
    ax_a.axhline(0.0, color=MUTED, lw=1.05, zorder=1)
    ax_a.grid(axis="y", color=GRID, lw=0.55)
    years = sorted(yearly["year"].unique())

    series_spec = [
        ("roll_rule", "active_quote", GOLD, "--", "o", "Roll rule (active)"),
        ("mlp_curve", "active_quote", PLUM, "--", "s", "MLP curve (active)"),
        ("curve_ridge", "active_quote", BLUE, "--", "^", "Curve Ridge (active)"),
        ("mlp_curve", "panama", PLUM, "-", "s", "MLP curve (Panama)"),
        ("curve_ridge", "panama", TEAL, "-", "^", "Curve Ridge (Panama)"),
    ]
    for model, conv, color, ls, mk, label in series_spec:
        part = yearly[(yearly["model"] == model) & (yearly["convention"] == conv)].sort_values("year")
        ax_a.plot(
            part["year"],
            part["gain_vs_persistence_pct"],
            linestyle=ls,
            marker=mk,
            color=color,
            lw=1.6,
            markersize=3.9,
            label=label,
            zorder=3 if conv == "panama" else 2,
        )

    ax_a.set_xticks(years, [str(y) for y in years], fontsize=7.6)
    ax_a.set_ylim(-1.35, 3.40)
    ax_a.set_yticks([-1, 0, 1, 2, 3])
    ax_a.set_xlabel("Expanding-window test year", labelpad=6)
    ax_a.set_ylabel("RMSE gain vs. persistence (%)", labelpad=4)
    ax_a.set_title("A   Year-by-year stability (2016–2023)", loc="left", pad=48)
    ax_a.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.05, 1.02),
        ncol=2,
        fontsize=7.0,
        columnspacing=0.8,
        handlelength=1.6,
    )

    # Panel B: Illusory active-quote Sharpe vs actual tradable Panama Sharpe (2016-2023)
    e_roll = econ[
        (econ["protocol"] == "rolling_2016_2023")
        & (econ["trained_convention"] == "active_quote")
    ].copy()
    e_avg = e_roll.groupby("model", as_index=False)[
        ["illusory_quote_sharpe", "tradable_gross_sharpe", "tradable_net5bp_sharpe"]
    ].mean()
    m_order = ["roll_rule", "curve_ridge", "rff_curve", "mlp_curve", "ar_ridge"]
    m_short = ["Roll\nrule", "Curve\nRidge", "RFF\ncurve", "MLP\ncurve", "AR\nRidge"]
    e_avg = e_avg.set_index("model").loc[m_order]

    x_pos = np.arange(len(m_order))
    w = 0.25
    ax_b.axhline(0.0, color=MUTED, lw=1.05, zorder=1)
    ax_b.grid(axis="y", color=GRID, lw=0.55)
    ax_b.bar(x_pos - w, e_avg["illusory_quote_sharpe"], width=w * 0.90, color=GOLD, zorder=2)
    ax_b.bar(x_pos, e_avg["tradable_gross_sharpe"], width=w * 0.90, color=TEAL, zorder=2)
    ax_b.bar(x_pos + w, e_avg["tradable_net5bp_sharpe"], width=w * 0.90, color=BLUE, zorder=2)

    handles_b = [
        Patch(facecolor=GOLD, label="Illusory active-quote"),
        Patch(facecolor=TEAL, label="Tradable Panama (gross)"),
        Patch(facecolor=BLUE, label="Tradable Panama (net 5 bp)"),
    ]
    ax_b.set_xticks(x_pos, m_short, fontsize=7.6)
    ax_b.set_ylim(-0.25, 3.30)
    ax_b.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax_b.set_xlabel("Model trained on active quotes", labelpad=6)
    ax_b.set_ylabel("Annualized Sharpe (mean h=1,5,22)", labelpad=4)
    ax_b.set_title("B   Paper vs. tradable Sharpe", loc="left", pad=48)
    ax_b.legend(
        handles=handles_b,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.02),
        ncol=1,
        fontsize=7.0,
        handlelength=1.2,
    )

    fig.savefig(out_dir / "rolling_stability.pdf", metadata=PDF_META)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).parent / "results" / "benchmark_distortion",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "paper",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    initialize()
    draw_convention_leaderboard(args.results, args.out)
    draw_mse_bias_decomposition(args.results, args.out)
    draw_rolling_stability(args.results, args.out)
    print(f"Saved 3 vector PDF figures to {args.out}")


if __name__ == "__main__":
    main()
