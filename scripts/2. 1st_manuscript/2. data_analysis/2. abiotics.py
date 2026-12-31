#!/usr/bin/env python3
"""Place beside 1. abiotics_data.csv. Requires pandas and matplotlib. Saves one PNG."""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import pandas as pd

BASE = Path(__file__).resolve().parent
CSV = BASE / "1. abiotics_data.csv"
DAY = "experimental days"
DPI = 1200
# Okabe–Ito palette, with redundant marker and line styles.
STYLES = {
    "ambient": ("#0072B2", "o", "-"),
    "warm": ("#E69F00", "s", "--"),
    "hot": ("#D55E00", "^", "-."),
}
PANELS = [
    ("temperature_c", "Temperature (°C)"),
    ("ph", "pH"),
    ("salinity_psu", "Salinity (psu)"),
    ("oxygen_pct", "Oxygen (%)"),
    ("chlorophyll_a", "Chlorophyll $a$ (µg L$^{-1}$)"),
    ("nitrate", "Nitrate (µmol L$^{-1}$)"),
    ("phosphate", "Phosphate (µmol L$^{-1}$)"),
    ("silicate", "Silicate (µmol L$^{-1}$)"),
]


def load_data():
    df = pd.read_csv(CSV)
    required = [DAY, "treatment"] + [
        f"{v}_{s}" for v, _ in PANELS for s in ("mean", "se")
    ]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {CSV.name}: {sorted(missing)}")
    df = df.loc[df[DAY] >= 3].sort_values(DAY)
    if df.duplicated([DAY, "treatment"]).any():
        raise ValueError("Expected one row per experimental day and treatment.")
    if set(df["treatment"]) != set(STYLES):
        raise ValueError("Expected ambient, warm and hot treatments.")
    return df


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
    fig, axes = plt.subplots(4, 2, figsize=(7, 9.25), sharex=True)
    fig.subplots_adjust(left=.113, right=.985, bottom=.068, top=.916,
                        hspace=.36, wspace=.34)
    handles = []
    for letter, ax, (var, label) in zip("abcdefgh", axes.flat, PANELS):
        mean, se = var + "_mean", var + "_se"
        for treatment, (color, marker, style) in STYLES.items():
            # Sampling days differ among variables. Retain measured zeros.
            s = df.loc[df["treatment"].eq(treatment)].dropna(subset=[mean])
            line, _, _ = ax.errorbar(
                s[DAY], s[mean], yerr=s[se], color=color, marker=marker,
                linestyle=style, lw=1.05, markersize=3.6, markeredgewidth=.45,
                markeredgecolor="white", elinewidth=.7, capsize=1.7,
                capthick=.7, label=treatment.capitalize(),
            )
            if letter == "a":
                line.set_label(treatment.capitalize())
                handles.append(line)
        ax.set_ylabel(label)
        ax.set_xticks([5, 10, 15, 20, 25])
        ax.set_xlim(2.4, max(27, df[DAY].max() + 1))
        ax.margins(y=.09)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.annotate(letter, (0, 1), xycoords="axes fraction",
                    xytext=(0, 4), textcoords="offset points",
                    ha="left", va="bottom", fontsize=11, weight="bold")
    fig.align_ylabels()
    fig.legend(handles=handles, ncol=3, loc="upper center", frameon=False,
               bbox_to_anchor=(.5, .995), fontsize=9, handlelength=3)
    fig.supxlabel("Experimental day", x=.53, y=.013, fontsize=10)
    return fig


def export(fig):
    output = BASE / "abiotics_LO_1200dpi.png"
    fig.savefig(output, format="png", dpi=DPI, facecolor="white")
    print("Saved", output)


if __name__ == "__main__":
    figure = plot(load_data())
    try:
        export(figure)
    finally:
        plt.close(figure)
