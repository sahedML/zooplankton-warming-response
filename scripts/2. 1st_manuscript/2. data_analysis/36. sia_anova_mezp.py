import pandas as pd
import pingouin as pg

# =========================
# Load data
# =========================
df = pd.read_csv("/Users/kanishkwa/Downloads/1st manuscript_df/5. sia_mezp_norm.csv")

# =========================
# Clean column names
# =========================
df.columns = [c.strip() for c in df.columns]

print("\nColumns in dataset:")
print(df.columns.tolist())

print("\nUnique sample names:")
print(df["sample"].unique())

# =========================
# Column names
# =========================
species_col = "sample"
original_tank_col = "tanks"
treatment_col = "treatment"
date_col = "date"

d15n_col = "d15N"
d13c_col = "d13C"

# =========================
# Create unique subject ID
# Required because tank IDs repeat across treatments
# =========================
df["subject_id"] = (
    df[treatment_col].astype(str)
    + "_tank_"
    + df[original_tank_col].astype(str)
)

subject_col = "subject_id"

# =========================
# Species/sample groups
# IMPORTANT: these match your file labels
# =========================
species_list = ["copepod", "cladocera"]

# =========================
# Store all RM-ANOVA outputs
# =========================
all_results = []

# =========================
# RM-ANOVA function
# =========================
def run_rm_anova(data, response, species_name):

    print("\n" + "=" * 70)
    print(f"{species_name} : RM-ANOVA for {response}")
    print("=" * 70)

    data_clean = data[
        [response, date_col, treatment_col, subject_col]
    ].dropna().copy()

    aov = pg.mixed_anova(
        data=data_clean,
        dv=response,
        within=date_col,
        between=treatment_col,
        subject=subject_col
    )

    aov.insert(0, "species", species_name)
    aov.insert(1, "isotope", response)

    print(aov)

    return aov

# =========================
# Run analyses
# =========================
for sp in species_list:

    sp_df = df[
        df[species_col].str.contains(sp, case=False, na=False)
    ].copy()

    print("\n")
    print("#" * 80)
    print(f"Running analyses for: {sp}")
    print("#" * 80)
    print(f"Rows: {len(sp_df)}")
    print(f"Subjects: {sp_df[subject_col].nunique()}")

    if len(sp_df) == 0:
        print(f"No data found for {sp}. Skipping.")
        continue

    all_results.append(run_rm_anova(sp_df, d15n_col, sp))
    all_results.append(run_rm_anova(sp_df, d13c_col, sp))

# =========================
# Save combined summary as CSV
# =========================
if len(all_results) > 0:
    summary_df = pd.concat(all_results, ignore_index=True)

    output_path = "/Users/kanishkwa/Downloads/1st manuscript_df/rm_anova_copepod_cladocera_summary.csv"

    summary_df.to_csv(output_path, index=False)

    print("\nAll analyses completed.")
    print(f"Summary CSV saved as: {output_path}")
else:
    print("\nNo RM-ANOVA results were generated.")