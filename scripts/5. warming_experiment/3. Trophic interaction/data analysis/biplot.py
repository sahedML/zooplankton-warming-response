import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

# Load the dataset
df = pd.read_csv("/Volumes/fishBase/docs/PhD-/right_away/summer_exp_2024/"
                 "trophic interactions/data analysis/trophic_interactions.csv")

# Filter for only cladocera, copepod, seston
filtered_df = df[df['organism'].isin(['cladocera', 'copepod', 'seston'])].copy()

# Convert date and format for faceting
filtered_df['date'] = pd.to_datetime(filtered_df['date'])
filtered_df['date_str'] = filtered_df['date'].dt.strftime('%Y-%m-%d')

# Color palette and markers
palette = {'∆+0°C': 'blue', '∆+2°C': 'orange', '∆+4°C': 'red'}
markers = {'cladocera': 'o', 'copepod': 's', 'seston': '^'}

# Plot
g = sns.FacetGrid(
    filtered_df,
    col='date_str',
    hue='treatment',
    palette=palette,
    hue_order=['∆+0°C', '∆+2°C', '∆+4°C'],
    col_wrap=2,
    height=4,
    aspect=1.2
)

g.map_dataframe(
    sns.scatterplot,
    x='d_13C/12C',
    y='d_15N/14N',
    style='organism',
    markers=markers,
    s=80
)

g.set_axis_labels("δ¹³C (‰)", "δ¹⁵N (‰)")
g.set_titles("Date: {col_name}")
for ax in g.axes.ravel():
    ax.grid(True)

# Custom legend handles
treatments = ['∆+0°C', '∆+2°C', '∆+4°C']
organisms = ['cladocera', 'copepod', 'seston']
colors = [palette[t] for t in treatments]
shapes = ['o', 's', '^']

treatment_handles = [mpatches.Patch(color=c, label=t) for t, c in zip(treatments, colors)]
organism_handles = [mlines.Line2D([], [], color='black', marker=s, linestyle='None', markersize=8, label=o)
                    for o, s in zip(organisms, shapes)]

# Add the custom legend to the bottom-right plot
g.axes[-1].legend(
    handles=treatment_handles + organism_handles,
    title="Treatment / Organism",
    loc='lower right',
    bbox_to_anchor=(0.0, 1.0)
)

plt.tight_layout()
plt.show()