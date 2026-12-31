import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# 1. Load data (run from the directory containing the Excel file).
file = '1. Final Microphytoplankton.xlsx'
df = pd.read_excel(file, sheet_name='Sheet1')
biomass = 'Total Carbon (µg C/L)'

# 2. Sum genus biomass within each class and mesocosm.
tank = df.groupby(['Treatment', 'Day', 'Tank', 'Class'], as_index=False)[biomass].sum(min_count=1)

# 3. Calculate arithmetic mean biomass across replicate mesocosms.
#    No log transformation: retain original units (µg C/L).
mean = tank.groupby(['Treatment', 'Day', 'Class'], as_index=False)[biomass].mean()
classes = sorted(df['Class'].dropna().unique())
treatments = ['(+0°C)', '(+2°C)', '(+4°C)']
titles = ['A   Ambient (+0°C)', 'B   Warm (+2°C)', 'C   Hot (+4°C)']

# Same colors and markers as the reference figure.
palette = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#56B4E9', '#CC79A7', '#882255']
colors = dict(zip(classes, palette))
markers = dict(zip(classes, ['o', 's', '^', 'D', 'v', 'P', 'X']))

# 4. Create three panels with identical linear y-axis limits.
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'axes.linewidth': 0.9,
    'svg.fonttype': 'none',
})
fig, axes = plt.subplots(1, 3, figsize=(14, 5.1), sharex=True, sharey=True)
ymax = max(1300, mean[biomass].max() * 1.05)
for ax, treatment, title in zip(axes, treatments, titles):
    subset = mean[mean['Treatment'] == treatment]
    for group in classes:
        data = subset[subset['Class'] == group].sort_values('Day')
        ax.plot(data['Day'], data[biomass], color=colors[group],
                marker=markers[group], markersize=5, linewidth=1.6,
                label=group)
    ax.set_title(title, loc='left', fontweight='bold', pad=12)
    ax.grid(False)
    ax.set_xticks([2, 7, 11, 16, 21, 25])
    ax.set_xlim(0.9, 26.1)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(MultipleLocator(200))
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='both', length=3.5, width=0.8)

axes[0].set_ylabel('Mean Biomass (µg C L⁻¹)', fontweight='bold')

# 5. Match the reference layout: shared x-label and vertical legend.
fig.subplots_adjust(left=0.077, right=0.734, bottom=0.16, top=0.865, wspace=0.12)
fig.supxlabel('Experimental Day', fontweight='bold', fontsize=13,
              x=(fig.subplotpars.left + fig.subplotpars.right) / 2, y=0.065)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.747, 0.51),
           ncol=1, frameon=False, prop={'size': 13, 'weight': 'bold'},
           labelspacing=0.65, borderaxespad=0)

# 6. Save a publication-quality transparent PNG in the working directory.
fig.savefig('Phytoplankton_Biomass_Wide_1200dpi.png', dpi=1200,
            transparent=True, bbox_inches='tight', pad_inches=0.1)
plt.show()
