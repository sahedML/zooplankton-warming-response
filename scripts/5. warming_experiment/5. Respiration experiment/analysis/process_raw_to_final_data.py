
import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter1d
import os

# Constants
O2_CONVERSION = 2.52  # µmol/L per 1% air saturation
CHAMBER_VOL_L = 0.0005  # 500 µL
META_PATH = "meta_data.csv"

# Load metadata
meta_df = pd.read_csv(META_PATH)

# File mapping structure
file_info = {
    'Eurytemora': {
        21: "eurytemora_21.csv",
        23: "eurytemora_23.csv",
        25: "eurytemora_25.csv"
    },
    'Daphnia': {
        21: "daphnia_21.csv",
        23: "daphnia_23.csv",
        25: "daphnia_25.csv"
    }
}

results = []

# Function to clean and convert oxygen values
def clean_column(col):
    return (
        col.astype(str)
        .str.replace(",", ".", regex=False)
        .str.extract(r"([-+]?[0-9]*\.?[0-9]+)")[0]
        .astype(float)
    )

# Main processing loop
for organism, temps in file_info.items():
    for temp, filepath in temps.items():
        df = pd.read_csv(filepath)
        meta = meta_df[(meta_df['organism'] == organism) &
                       (meta_df['treatment'] == temp) &
                       (meta_df['count'] > 0)]

        # Collect respiration rates per well
        all_resp = []

        for _, row in meta.iterrows():
            well = row['well'].upper()
            count = row['count']
            if well not in df.columns or count == 0:
                continue

            raw = df[[well, 'duration']].copy()
            raw[well] = clean_column(raw[well])
            raw['time_hours'] = raw['duration'] / 60
            raw['hour'] = raw['time_hours'].astype(int)
            grouped = raw.groupby('hour')[well].mean().reset_index()
            grouped['resp_rate'] = -grouped[well].diff()
            grouped['resp_rate_umol_per_ind_hr'] = (
                grouped['resp_rate'] * O2_CONVERSION * CHAMBER_VOL_L / count
            )
            grouped['well'] = well
            all_resp.append(grouped[['hour', 'resp_rate_umol_per_ind_hr']])

        # Mean per hour across wells
        if all_resp:
            hourly_resp = pd.concat(all_resp).groupby('hour')['resp_rate_umol_per_ind_hr'].mean().reset_index()
        else:
            continue

        # Mean oxygen saturation across wells
        wells = meta['well'].str.upper().tolist()
        valid_cols = [w for w in wells if w in df.columns]
        df[valid_cols] = df[valid_cols].apply(clean_column)
        df['mean_oxygen'] = df[valid_cols].mean(axis=1)
        df['time_hours'] = df['duration'] / 60
        df = df[df['time_hours'] <= 12]
        smoothed_oxygen = gaussian_filter1d(df['mean_oxygen'], sigma=2)
        df['smoothed_oxygen'] = smoothed_oxygen
        df['rounded_hour'] = df['time_hours'].astype(int)

        # Merge respiration and oxygen data
        for _, row in hourly_resp.iterrows():
            hour = int(row['hour'])
            match = df[df['rounded_hour'] == hour]
            oxygen = match['smoothed_oxygen'].mean() if not match.empty else None

            results.append({
                "organism": organism,
                "temperature": temp,
                "hour": hour,
                "respiration_rate_umol_per_ind_hr": row['resp_rate_umol_per_ind_hr'],
                "smoothed_oxygen_saturation_percent": oxygen
            })

# Export final dataset
output_df = pd.DataFrame(results)
output_df.to_csv("hourly_respiration_and_oxygen_data.csv", index=False)
print("Data saved to 'hourly_respiration_and_oxygen_data.csv'")
