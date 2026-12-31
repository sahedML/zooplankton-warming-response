
import pandas as pd
import matplotlib.pyplot as plt

# Load processed data
df = pd.read_csv("hourly_respiration_and_oxygen_data.csv")

# Define colors
temp_colors = {21: 'blue', 23: 'gold', 25: 'red'}

# Create 6-panel plot
fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(16, 8), sharey=False)

for i, organism in enumerate(['Eurytemora', 'Daphnia']):
    for j, temp in enumerate([21, 23, 25]):
        ax = axes[i, j]
        ax2 = ax.twinx()

        # Filter data
        subset = df[(df['organism'] == organism) & (df['temperature'] == temp)]

        # Bar plot for respiration rate
        ax.bar(subset['hour'], subset['respiration_rate_umol_per_ind_hr'],
               color=temp_colors[temp], edgecolor='black')

        # Line plot for smoothed oxygen saturation
        ax2.plot(subset['hour'], subset['smoothed_oxygen_saturation_percent'],
                 color='gray', linestyle='--', marker='o')

        # Titles and labels
        ax.set_title(f"{organism} at {temp}°C")
        ax.set_xlabel("Hour")
        if j == 0:
            ax.set_ylabel("Respiration Rate (µmol O₂ / ind / hr)")
        if j == 2:
            ax2.set_ylabel("O₂ Saturation (% air sat)", color='gray')
            ax2.tick_params(axis='y', colors='gray')

        ax.set_xticks(range(1, 13))
        ax.grid(True, axis='y')

plt.tight_layout()
plt.show()
