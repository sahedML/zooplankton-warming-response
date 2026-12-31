#!/usr/bin/env python3
"""Six-panel descriptive OLS plot. Requires pandas, numpy, scipy and matplotlib.
Place beside 15. regression_abundance.csv. Only one PNG is exported.
Nominal p-values and 95% mean-response intervals ignore repeated tank measurements.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import linregress, t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
DATA = HERE / '15. regression_abundance.csv'
OUTPUT = HERE / 'regression_abundance_LO_1200dpi.png'
RESPONSES = ['Copepoda', 'Diplostraca']
PREDICTORS = ['diatoms', 'microzooplankton', 'cyanobacteria']
COLORS = {'Early': '#0072B2', 'Late': '#D55E00'}
MARKERS = {1:'o', 2:'s', 3:'^', 4:'D'}


def load_data():
    path = DATA if DATA.exists() else HERE / '1. regression_abundance.csv'
    df = pd.read_csv(path)
    df['week_num'] = df.week.str.extract(r'(\d+)')[0].astype(int)
    for name in RESPONSES + PREDICTORS:
        df[name] = pd.to_numeric(df[name], errors='raise')
    # Preserve the original cross-panel exclusion before all log transformations.
    excluded = (df.week_num == 4) & (df.diatoms == 0)
    print(f'Excluded {excluded.sum()} Week 4 row(s) with zero diatoms from every panel.')
    df = df.loc[~excluded].copy()
    df['period'] = np.where(df.week_num <= 2, 'Early', 'Late')
    for name in RESPONSES + PREDICTORS:
        df[name] = np.log10(df[name] + 1)
    return df


def draw_phase(ax, data, predictor, response, phase):
    sub = data.loc[data.period == phase].dropna(subset=[predictor, response])
    x, y = sub[predictor].to_numpy(), sub[response].to_numpy()
    color = COLORS[phase]
    fit = linregress(x, y)
    xx = np.linspace(x.min(), x.max(), 160)
    yy = fit.intercept + fit.slope * xx
    # Pointwise 95% confidence interval for the fitted mean.
    n = len(x)
    residual = y - (fit.intercept + fit.slope*x)
    mse = residual @ residual / (n - 2)
    se = np.sqrt(mse * (1/n + (xx-x.mean())**2 / np.sum((x-x.mean())**2)))
    delta = t.ppf(.975, n-2) * se
    ax.fill_between(xx, yy-delta, yy+delta, color=color, alpha=.13, linewidth=0)
    ax.plot(xx, yy, color=color, lw=1.25, ls='-' if phase=='Early' else '--')
    for week, wk in sub.groupby('week_num'):
        ax.scatter(wk[predictor], wk[response], s=18, marker=MARKERS[week],
                   color=color, edgecolor='black', linewidth=.35, zorder=3)
    p = r'$P$ < 0.001' if fit.pvalue < .001 else f'$P$ = {fit.pvalue:.3f}'
    early = phase == 'Early'
    ax.text(.025 if early else .975, .992,
            f'{phase}\nβ = {fit.slope:.3f}\n{p}', color=color, fontsize=7.6,
            ha='left' if early else 'right', va='top', linespacing=1.14,
            transform=ax.transAxes)


def main():
    df = load_data()
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Arial','Times New Roman','Liberation Sans') if f in fonts),
                'DejaVu Sans')
    if font not in ('Arial','Times New Roman'):
        warnings.warn(f'Using {font}. Install Arial or Times New Roman for submission.')
    plt.rcParams.update({'font.family':font, 'font.size':8, 'axes.labelsize':9,
                         'mathtext.fontset':'custom', 'mathtext.rm':font,
                         'mathtext.it':font+':italic', 'mathtext.bf':font+':bold',
                         'mathtext.cal':font, 'axes.grid':False, 'axes.linewidth':.7,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'xtick.major.size':3, 'ytick.major.size':3})
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.6), sharex='col', sharey=True)
    fig.subplots_adjust(left=.109, right=.985, bottom=.125, top=.872,
                        wspace=.135, hspace=.23)
    for i, response in enumerate(RESPONSES):
        for j, predictor in enumerate(PREDICTORS):
            ax = axes[i,j]
            for phase in COLORS:
                draw_phase(ax, df, predictor, response, phase)
            ax.annotate('abcdef'[3*i+j], (0,1), xycoords='axes fraction',
                        xytext=(0,5), textcoords='offset points', weight='bold',
                        fontsize=11, va='bottom')
            ax.set_ylim(0,3)
            ax.set_yticks(np.arange(0,3.01,.5))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.margins(x=.065)
            if i == 1:
                ax.set_xlabel(predictor.capitalize() + '\n' + r'$\log_{10}$(cells L$^{-1}$ + 1)', fontsize=8.5)
            if j == 0:
                ax.set_ylabel(response + '\n' + r'$\log_{10}$(ind. L$^{-1}$ + 1)', fontsize=8.5)
    handles = [Line2D([], [], marker=marker, markersize=5, markeredgecolor='black',
                      markeredgewidth=.4, color=COLORS['Early' if w<=2 else 'Late'],
                      linestyle='none', label=f'Week {w}') for w,marker in MARKERS.items()]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False,
               fontsize=9, handletextpad=.3)
    fig.savefig(OUTPUT, dpi=1200, facecolor='white')
    plt.close(fig)
    print('Saved', OUTPUT)


if __name__ == '__main__':
    main()
