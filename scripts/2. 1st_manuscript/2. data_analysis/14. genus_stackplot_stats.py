"""Plot four genera, excluding separately recorded copepodites. Pass CSV path as first argument."""
import warnings
from matplotlib import font_manager
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.patches import Patch
ROOT = Path(__file__).resolve().parent
METRICS = ['abundance (ind/L)', 'biomass (µg/L)']
CATEGORIES = ['Eurytemora', 'Cyclops', 'Daphnia', 'Bosmina']
TREATMENTS = ['Ambient', 'Warm', 'Hot']
WEEKS = [1, 2, 3, 4]


def load_data(path):
    """Read the original CSV format and exclude all non-target categories."""
    try:
        raw = pd.read_csv(path, encoding='utf-8-sig')
    except UnicodeDecodeError:
        raw = pd.read_csv(path, encoding='latin1')
    raw['week'] = raw['date'].str.extract(r'(\d+)').astype(int)
    return raw.loc[raw['category'].isin(CATEGORIES)].copy()


def choose_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Arial", "Times New Roman"):
        if name in installed:
            return name
    fallback = "Liberation Sans" if "Liberation Sans" in installed else "DejaVu Sans"
    warnings.warn(f"Using {fallback}. Install Arial or Times New Roman and rerun for submission.")
    return fallback


def make_stackplot(raw, root=ROOT):
    """Plot equal-tank-weighted means in the original nine-panel figure."""
    metrics, categories, treatments, weeks = METRICS, CATEGORIES, TREATMENTS, WEEKS
    titles = TREATMENTS

    # Okabe–Ito palette; the same color denotes the same genus in every panel.
    colors = {
        'Eurytemora': '#0072B2',  # Blue
        'Cyclops': '#E69F00',     # Orange
        'Daphnia': '#009E73',     # Bluish green
        'Bosmina': '#CC79A7',     # Reddish purple
    }

    # Average within tank first, then across replicate tanks (equal weighting).
    tank_means = raw.groupby(['treatment', 'week', 'tanks', 'category'], as_index=False)[metrics].mean()
    means = tank_means.groupby(['treatment', 'week', 'category'], as_index=False)[metrics].mean()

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


    # Calculate percentages in each tank before averaging the three tanks.
    keys = ['treatment', 'week', 'tanks']
    abundance = tank_means.pivot(index=keys, columns='category', values=metrics[0])[categories]
    if (abundance.shape != (36, 4) or tank_means[metrics].isna().any().any()
            or abundance.isna().any().any() or (tank_means[metrics] < 0).any().any()
            or not abundance.groupby(level=[0, 1]).size().eq(3).all()):
        raise ValueError("Expected complete observations for four genera and three tanks per treatment-week.")
    total = abundance.sum(axis=1)
    if (total <= 0).any():
        raise ValueError("Relative abundance is undefined for an empty tank.")
    copepods = 100 * abundance[['Eurytemora', 'Cyclops']].sum(axis=1) / total
    percentages = copepods.groupby(level=[0, 1]).mean()
    groups = {'Copepoda': '#384677', 'Diplostraca': '#AA4825'}
    labels = ['Abundance (ind. L$^{-1}$)', 'Biomass (µg DW L$^{-1}$)', 'Relative abundance (%)']
    fig, axs = plt.subplots(3, 3, figsize=(7.5, 7.3), sharex=True, sharey='row')
    fig.subplots_adjust(left=.095, right=.985, top=.882, bottom=.055,
                        wspace=.14, hspace=.36)
    for i, row in enumerate(axs):
        if i < 2:
            metric = metrics[i]
            peak = means.groupby(['treatment', 'week'])[metric].sum().max()
            upper = max(100, np.ceil(peak / 25) * 25)
        else:
            upper = 100
        for j, (ax, treatment) in enumerate(zip(row, treatments)):
            if i < 2:
                values = (means.loc[means.treatment.eq(treatment)]
                          .pivot(index='week', columns='category', values=metric)
                          .reindex(index=weeks, columns=categories))
                palette = colors
            else:
                y = percentages.loc[treatment].reindex(weeks)
                values = pd.DataFrame({'Copepoda': y, 'Diplostraca': 100 - y})
                palette = groups
                ax.axhline(50, ls="--", color="black", lw=.65, alpha=.7, zorder=2)
            if values.isna().any().any():
                raise ValueError(f'Missing data for {treatment}.')
            bottom = np.zeros(len(weeks))
            for name, color in palette.items():
                heights = values[name].to_numpy()
                ax.bar(weeks, heights, bottom=bottom, width=.78, color=color,
                       edgecolor='#303030', linewidth=.35)
                if i == 2:
                    for x, h, base in zip(weeks, heights, bottom):
                        if h >= 14:
                            ax.text(x, base + h/2, f'{h:.1f}%', ha='center',
                                    va='center', color='white', weight='bold', fontsize=7)
                bottom += heights
            ax.set(xlim=(.5, 4.5), ylim=(0, upper))
            ax.set_xticks(weeks, [f'Week {k}' for k in weeks], fontsize=7.5)
            ax.yaxis.set_major_locator(MultipleLocator(25))
            ax.tick_params(axis='x', length=3 if i == 2 else 0)
            if i == 0:
                ax.set_title(titles[j], fontsize=9, weight='bold', pad=7)
            if j == 0:
                ax.set_ylabel(labels[i])
            ax.annotate('abcdefghi'[3*i+j], (0, 1), xycoords='axes fraction',
                        xytext=(0, 5), textcoords='offset points', ha='left',
                        va='bottom', weight='bold', fontsize=11)
    fig.legend(handles=[Patch(color=c, label=rf"$\mathit{{{n}}}$ spp.") for n, c in colors.items()],
               loc='upper center', ncol=4, frameon=False, fontsize=9, columnspacing=1.5)
    fig.legend(handles=[Patch(color=c, label=n) for n, c in groups.items()],
               loc='center', bbox_to_anchor=(.54,.333), ncol=2, frameon=False, fontsize=9)
    output = root / 'MeZP_treatments_1200dpi.png'
    fig.savefig(output, dpi=1200, facecolor='white')
    plt.close(fig)
    print("Saved", output)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path)
    parser.add_argument('--input', type=Path)
    args = parser.parse_args()
    source = args.input or args.csv or (ROOT / '4. biotic.csv')
    if not (args.input or args.csv) and not source.exists():
        source = ROOT / '4. biotic(2).csv'
    if not source.is_file():
        parser.error(f'Cannot find {source}. Supply the biotic CSV with --input.')
    print("Reading", source)
    raw = load_data(source)
    make_stackplot(raw)
