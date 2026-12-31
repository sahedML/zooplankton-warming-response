# working with abiotic dataset from the mesocosm experiment, summer 2024
# analyzing abiotic data and generating plots
# sahed ahmed palash
# IMF, Uni Hamburg
# September 2024

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # For enhanced aesthetics

# Import dataset
df = pd.read_csv("/Volumes/fishBase/docs/PhD-/right_away/meso_summer/data/abiotic/abiotic_data.csv")
df["date"] = pd.to_datetime(df["date"])
df["tank"] = pd.Categorical(df["tank"])
# print(df)

# Grouped by temp, ph, salinity, oxygen
df = df.groupby(["date", "chamber"])["sal_psu"].mean().unstack()
df.index = pd.to_datetime(df.index)

# Check the columns to see the chamber names
# print("Chamber names (columns):", df.columns)


# Set the style using seaborn
sns.set(style="whitegrid")  # Choose a style: whitegrid, darkgrid, ticks, etc.

# Create the plot
plt.figure(figsize=(12, 7))

# Define custom labels for the legend based on the actual chamber names
custom_labels = {
    df.columns[0]: '23°C',  # First chamber name
    df.columns[1]: '21°C',  # Second chamber name
    df.columns[2]: '25°C',  # Third chamber name
    # Add more mappings as needed if you have more chambers
}

# Define line styles and colors for temperature and mean lines
line_styles = ['-', '-', '-']
colors = sns.color_palette("husl", len(df.columns))  # Use a color palette from seaborn

# Plot each chamber's temperature
for i, sal_psu in enumerate(df.columns):
    # Plot temperature line with different line styles and colors
    line, = plt.plot(df.index, df[sal_psu], label=custom_labels.get(sal_psu, sal_psu),
                     marker='o', linestyle=line_styles[i % len(line_styles)], color=colors[i])
"""
    # Calculate mean and plot the mean line with the same color
    mean_temp = df[sal_psu].mean()
    plt.axhline(mean_temp, color=line.get_color(), linestyle='--',
                label=f'Mean of {custom_labels.get(sal_psu, sal_psu)}', alpha=0.7)
"""
# Add labels and title with enhanced fonts
plt.ylabel('Salinity (psu)', fontsize=16, fontweight='bold')
plt.title("Trends in Climate Chambers", fontsize=22, loc='center', pad=20, y=1.05, fontweight='bold')

# Display legend with a custom position
plt.legend(bbox_to_anchor=(0.195, 0.76), loc='center')

# Rotate the x-axis labels for better readability
plt.xticks(fontsize=12, rotation=45)

# Show the plot with a tight layout
plt.tight_layout()
plt.grid(True)  # Add grid for better readability
plt.show()
