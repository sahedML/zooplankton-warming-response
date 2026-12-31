#!/usr/bin/env python3
"""Plot weekly tank totals and means ± SE. Save only a 1200 dpi PNG.
Place this script beside 4. biotic.csv or 4. biotic(2).csv.
Requires pandas, numpy and matplotlib.
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent

DPI = 1200
WEEKS = ["week 1", "week 2", "week 3", "week 4"]
# Colour, open marker, line style and horizontal separation within a week.
STYLES = {
    "Ambient": ("#0072B2", "o", "-", -0.13),
    "Warm": ("#E69F00", "s", "--", 0.0),
    "Hot": ("#D55E00", "^", "-.", 0.13),
}
PANELS = [
    ("abundance (ind/L)", "Total abundance (ind. L$^{-1}$)"),
    ("biomass (µg/L)", "Total biomass (µg DW L$^{-1}$)"),
]


def load_data():
    paths = [BASE / name for name in ("4. biotic.csv", "4. biotic(2).csv")]
    csv = next((p for p in paths if p.is_file()), None)
    if csv is None:
        raise FileNotFoundError("Place 4. biotic.csv or 4. biotic(2).csv beside this script.")
    print("Reading", csv)
    try:
        df = pd.read_csv(csv, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(csv, encoding="latin1")
    keys = ["treatment", "date", "tanks"]
    values = [name for name, _ in PANELS]
    if df.duplicated(keys + ["category"]).any():
        raise ValueError("Duplicate category within a tank and week.")
    if df[keys + values + ["category"]].isna().any().any():
        raise ValueError("Missing tank, category, week, treatment or measurement.")
    if set(df.date) != set(WEEKS) or set(df.treatment) != set(STYLES):
        raise ValueError("Expected weeks 1–4 and Ambient, Warm and Hot.")
    groups = df.groupby(keys, observed=True)
    if not groups.size().eq(df.category.nunique()).all():
        raise ValueError("Incomplete category list for a tank and week.")
    totals = groups[values].sum().reset_index()
    sizes = totals.groupby(["treatment", "date"]).size()
    if len(sizes) != 12 or not sizes.eq(3).all():
        raise ValueError("Expected three tanks for each treatment and week.")
    return totals


def choose_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Arial", "Times New Roman"):
        if name in installed:
            return name
    fallback = "Liberation Sans" if "Liberation Sans" in installed else "DejaVu Sans"
    warnings.warn(f"Using {fallback}. Install Arial or Times New Roman and rerun for submission.")
    return fallback


def plot(df):
    font = choose_font()
    print("Figure font:", font)
    plt.rcParams.update({
        "font.family": font, "mathtext.fontset": "custom",
        "mathtext.cal": font, "mathtext.rm": font, "mathtext.it": font + ":italic",
        "mathtext.bf": font + ":bold", "ps.fonttype": 42,
        "font.size": 8, "axes.labelsize": 9, "axes.linewidth": 0.7,
        "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.25))
    fig.subplots_adjust(left=.105, right=.985, bottom=.12, top=.79, wspace=.34)
    handles = []
    for letter, ax, (column, ylabel) in zip("ab", axes, PANELS):
        for treatment, (color, marker, style, offset) in STYLES.items():
            sub = df.loc[df.treatment.eq(treatment)]
            # Each row is one tank total. Only compute summaries used in the figure.
            weekly = sub.groupby("date")[column].agg(["mean", "sem"]).reindex(WEEKS)
            x = np.arange(1, 5) + offset
            tank_x = sub.date.map(dict(zip(WEEKS, x)))
            ax.plot(x, weekly["mean"], color=color, ls=style, lw=1.35)
            ax.errorbar(x, weekly["mean"], yerr=weekly["sem"], fmt="none",
                        ecolor="black", elinewidth=.75, capsize=2, capthick=.75, zorder=3)
            ax.scatter(tank_x, sub[column], marker=marker, edgecolors=color,
                       facecolors="none", s=18, linewidths=.9, zorder=4, clip_on=False)
            if letter == "a":
                handles.append(Line2D([], [], color=color, marker=marker,
                                      markerfacecolor="none", markersize=4.5,
                                      ls=style, lw=1.35, label=treatment))
        ax.set(xlim=(.65, 4.35), xticks=[1, 2, 3, 4], xticklabels=[f"Week {i}" for i in range(1, 5)],
               ylabel=ylabel, ylim=(0, 180), yticks=np.arange(0, 181, 30))
        ax.spines["bottom"].set_position(("outward", 4))
        ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(0, 5),
                    textcoords="offset points", ha="left", va="bottom",
                    fontsize=11, weight="bold")
    fig.legend(handles=handles, ncol=3, loc="upper center", frameon=False,
               bbox_to_anchor=(.5, 1), fontsize=9, handlelength=3)
    return fig


def export(fig):
    output = BASE / "total_abun_biom_LO_weeks_1200dpi.png"
    fig.savefig(output, format="png", dpi=DPI, facecolor="white")
    print("Saved", output)


if __name__ == "__main__":
    figure = plot(load_data())
    try:
        export(figure)
    finally:
        plt.close(figure)
