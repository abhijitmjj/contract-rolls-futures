"""Draw the contract-roll paper's figures from the pinned canola quotes and scored files."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BLUE = "#205C80"
TEAL = "#167D73"
GOLD = "#A6522B"
INK = "#21343D"
MUTED = "#586975"
GRID = "#DDE4E7"
PDF_META = {"CreationDate": None, "ModDate": None}


def initialize():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.titleweight": "bold", "axes.titlesize": 10, "axes.labelcolor": INK,
        "axes.edgecolor": GRID, "text.color": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "xtick.major.size": 0, "ytick.major.size": 0,
        "pdf.fonttype": 42, "axes.axisbelow": True, "savefig.facecolor": "white"
    })


def draw_canola(study, out):
    raw = pd.read_csv(study / "data/raw/CANOLA.csv.gz", parse_dates=["DATETIME"])
    raw = raw.dropna(subset=["PRICE", "PRICE_CONTRACT"]).sort_values("DATETIME", kind="stable")
    raw["session"] = raw.DATETIME.dt.normalize()
    quotes = raw.drop_duplicates("session", keep="last").set_index("session")
    x = quotes.loc["2021-02-26":"2021-03-01"].copy()
    assert len(x) == 2
    current, following = x.PRICE_CONTRACT.astype(int)
    def mark(row, contract):
        for role in ["PRICE", "CARRY", "FORWARD"]:
            if row[role + "_CONTRACT"] == contract and pd.notna(row[role]):
                return row[role]
        raise ValueError(f"Unavailable contract {contract}")
    may = [mark(row, current) for _, row in x.iterrows()]
    july = [mark(row, following) for _, row in x.iterrows()]
    plotted = x.PRICE.to_list()
    components = [july[0] - may[0], july[1] - july[0], plotted[1] - plotted[0]]
    assert np.isclose(sum(components[:2]), components[-1]) and may[1] > may[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.05, 2.96), gridspec_kw={"width_ratios": [1.0, 1.05]})
    fig.subplots_adjust(left=.04, right=.985, top=.85, bottom=.18, wspace=.43)
    a.set_title("A   Two delivery contracts", loc="left", pad=11)
    a.plot([0, 1], may, "-o", color=TEAL, lw=2.3, markersize=5, zorder=3)
    a.plot([0, 1], july, "-s", color=BLUE, lw=2.3, markersize=5, zorder=3)
    a.plot([0, 1], plotted, "--", color=GOLD, lw=1.9)
    a.scatter([0, 1], plotted, facecolors="none", edgecolors=GOLD, s=90, linewidths=1.3, zorder=4)
    for i in [0, 1]:
        a.text(i, may[i] + 2.5, f"May {may[i]:.2f}", color=TEAL, ha="center", va="bottom", fontsize=8.4)
        a.text(i, july[i] - 2.5, f"July {july[i]:.2f}", color=BLUE, ha="center", va="top", fontsize=8.4)
    a.text(.48, 719.0, "Active quote", color=GOLD, ha="center", va="center", fontsize=8.2,
           bbox={"facecolor":"white","edgecolor":"none","pad":.9})
    a.set_xlim(-.27, 1.27); a.set_ylim(688, 754); a.set_yticks([])
    a.set_xticks([0, 1], ["26 Feb", "1 Mar"]); a.set_xlabel("2021 observed sessions", labelpad=8)
    b.set_title("B   The active-quote change", loc="left", pad=11)
    b.axvline(0, lw=1.1, color=MUTED)
    for y, number, label, color in zip([2, 1, 0], components,
            ["July minus May at origin", "July price change", "Active-quote change"],
            [BLUE, TEAL, GOLD]):
        b.barh(y, number, height=.22, color=color)
        b.text(-32.5, y+.27, label, ha="left", va="center", fontsize=8.4)
        b.text(number + (1 if number >= 0 else -1), y, f"{number:+.2f}", va="center",
               ha="left" if number >= 0 else "right", fontsize=8.4, color=color)
    b.set_xlim(-44, 26); b.set_ylim(-.44, 2.57); b.set_yticks([]); b.set_xticks([-30, -15, 0, 15])
    b.set_xlabel("Canadian dollars per metric tonne", labelpad=8)
    fig.savefig(out / "canola_roll.pdf", metadata=PDF_META)
    plt.close(fig)


def record(frame, **keys):
    mask = pd.Series(True, index=frame.index)
    for key, value in keys.items():
        mask &= frame[key].eq(value)
    selected = frame[mask]
    if len(selected) != 1:
        raise ValueError(f"Expected one result for {keys}, found {len(selected)}")
    return selected.iloc[0]


def interval(ax, y, row, color, marker):
    est, low, high = row[["gain_pct", "ci_low_pct", "ci_high_pct"]]
    ax.plot([low, high], [y, y], color=color, lw=1.65, solid_capstyle="round")
    ax.plot([low, high], [y, y], "|", color=color, markersize=6.0)
    ax.plot(est, y, marker=marker, color=color, markersize=5.5)
    return est


def draw_targets(study, out):
    scores = pd.read_csv(study / "results/aggregate.csv")
    paired = pd.read_csv(study / "results/common_support_scores.csv")
    fig, ax = plt.subplots(figsize=(7.05, 2.85))
    fig.subplots_adjust(left=.35, right=.975, top=.83, bottom=.20)
    ax.set_ylim(-.55, 2.47); ax.set_xlim(-.59, 2.24)
    ax.axvline(0, lw=1.15, color=MUTED); ax.grid(axis="x", linewidth=.55, color=GRID)
    base = [("simple_selected", TEAL, "o", .115), ("persistence", BLUE, "s", -.115)]
    for y, frame, target in [(2, scores, "fixed_contract"), (1, paired, "active_quote"),
                              (0, scores, "active_quote")]:
        for comparator, color, marker, offset in base:
            row = record(frame, model="curve", target=target, block=22, comparator=comparator)
            interval(ax, y+offset, row, color, marker)
    ax.set_yticks([2, 1, 0], ["Origin contract\n34,300 windows",
                              "Active quote, matched\n34,300 windows", "Active quote, all\n35,579 windows"])
    ax.tick_params(axis="y", pad=11)
    ax.set_xticks([-.5, 0, .5, 1, 1.5, 2])
    ax.set_xlabel("Reduction in geometric mean RMSE (%)", labelpad=7)
    for comparator, color, marker, _ in base:
        label = {"simple_selected":"Selected price-only forecast", "persistence":"Persistence"}[comparator]
        ax.plot([], [], color=color, marker=marker, label=label, lw=1.6, markersize=5)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.46, 1.015), ncol=2,
              handlelength=1.5, columnspacing=2.0, fontsize=8.7)
    fig.savefig(out / "target_results.pdf", metadata=PDF_META)
    plt.close(fig)


def draw_controls(study, out):
    scores = pd.read_csv(study / "results/roll_control_scores.csv")
    models = ["curve", "jump_unit", "simple_plus_jump", "jump_only", "slope_only", "roll_selected"]
    labels = ["Full model", "Roll term alone", "Price-only + roll term", "Fitted roll term + price-only",
              "Fitted slopes + price-only", "Validation-selected roll rule"]
    fig, (a, b) = plt.subplots(1, 2, sharey=True, figsize=(7.05, 3.05))
    fig.subplots_adjust(left=.30, right=.975, top=.86, bottom=.18, wspace=.27)
    for ax in [a, b]:
        ax.axvline(0, lw=1.1, color=MUTED)
        ax.grid(axis="x", linewidth=.55, color=GRID)
        ax.set_ylim(-.55, 5.55)
    a.set_title("A   Each vs. price-only", fontsize=9.6, loc="left", pad=9)
    b.set_title("B   Full model vs. each", fontsize=9.6, loc="left", pad=9)
    a.set_xlim(-.15, 2.82); a.set_xticks([0, 1, 2]); b.set_xlim(-.8, 1.35); b.set_xticks([-.5, 0, .5, 1.0])
    a.set_yticks(range(5, -1, -1),labels); a.tick_params(axis="y", pad=9, labelsize=8.4)
    for y, model in zip(range(5, -1, -1), models):
        r = record(scores, model=model, block=22, comparator="simple_selected")
        interval(a, y, r, TEAL, "o")
        if model != "curve":
            r = record(scores, model="curve", block=22, comparator=model)
            interval(b, y, r, BLUE, "s")
        else:
            b.text(0, y, "same model", color=MUTED, ha="center", va="center", fontsize=7.5,
                   bbox={"facecolor":"white","edgecolor":"none","pad":1})
    fig.text(.63, .02, "Reduction in geometric mean RMSE (%)", ha="center", fontsize=9)
    fig.savefig(out / "roll_controls.pdf", metadata=PDF_META)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    initialize()
    draw_canola(args.study, args.out)
    draw_targets(args.study, args.out)
    draw_controls(args.study, args.out)


if __name__ == "__main__":
    main()
