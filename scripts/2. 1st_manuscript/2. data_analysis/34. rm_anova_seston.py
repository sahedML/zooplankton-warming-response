"""
Repeated-measures ANOVA for seston isotope data
------------------------------------------------
This script runs separate normal RM-ANOVA / mixed repeated-measures ANOVA for:
    1) delta 15N (d15N)
    2) delta 13C (d13C)

Design:
    - Dependent variable: d15N or d13C
    - Between-subject factor: treatment
    - Within-subject/time factor: date
    - Subject/replicate: tank nested within treatment

Input file expected:
    6. sia_seston_norm.csv

Required packages:
    pandas, pingouin, openpyxl

Install if needed:
    pip install pandas pingouin openpyxl
"""

import os
import pandas as pd
import pingouin as pg
# ---------------------------------------------------------------------
# 1. File paths
# ---------------------------------------------------------------------
INPUT_FILE = "/Users/kanishkwa/Downloads/1st manuscript_df/6. sia_seston_norm.csv"
OUTPUT_EXCEL = "/Users/kanishkwa/Downloads/1st manuscript_df/rm_anova_seston_results.xlsx"
OUTPUT_CSV_D15N = "/Users/kanishkwa/Downloads/1st manuscript_df/rm_anova_d15N_results.csv"
OUTPUT_CSV_D13C = "/Users/kanishkwa/Downloads/1st manuscript_df/rm_anova_d13C_results.csv"

# ---------------------------------------------------------------------
# 2. Read data
# ---------------------------------------------------------------------
# The uploaded file uses semicolon separators and decimal commas.
df = pd.read_csv(INPUT_FILE, sep=";", decimal=",", encoding="utf-8-sig")

# Clean column names
df.columns = df.columns.str.strip()

print("Data preview:")
print(df.head())
print("\nColumns:")
print(df.columns.tolist())


# ---------------------------------------------------------------------
# 3. Prepare variables
# ---------------------------------------------------------------------
required_cols = ["date", "treatment", "tank", "d13C", "d15N"]
missing_cols = [col for col in required_cols if col not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# Make sure isotope columns are numeric
for col in ["d13C", "d15N"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows with missing key values
df = df.dropna(subset=["date", "treatment", "tank", "d13C", "d15N"]).copy()

# Important:
# Tank numbers are repeated across treatments, so tank must be nested within treatment.
# Example: ambient tank 1 and warm tank 1 are different experimental units.
df["subject"] = df["treatment"].astype(str) + "_tank" + df["tank"].astype(str)

# Optional ordering of weeks and treatments
week_order = ["week 1", "week 2", "week 3", "week 4"]
treatment_order = ["ambient", "warm", "hot"]

df["date"] = pd.Categorical(df["date"], categories=week_order, ordered=True)
df["treatment"] = pd.Categorical(df["treatment"], categories=treatment_order, ordered=True)

# Sort data
df = df.sort_values(["treatment", "subject", "date"])


# ---------------------------------------------------------------------
# 4. Function to run RM-ANOVA
# ---------------------------------------------------------------------
def run_rm_anova(data, dv):
    """Run mixed repeated-measures ANOVA using Pingouin."""
    print("\n" + "=" * 70)
    print(f"RM-ANOVA for {dv}")
    print("=" * 70)

    result = pg.mixed_anova(
        data=data,
        dv=dv,
        within="date",
        between="treatment",
        subject="subject",
        correction=True,  # applies Greenhouse-Geisser correction where needed
        effsize="np2",    # partial eta squared
    )

    # Round numeric columns for easier viewing
    result_rounded = result.copy()
    for col in result_rounded.select_dtypes(include="number").columns:
        result_rounded[col] = result_rounded[col].round(4)

    print(result_rounded.to_string(index=False))
    return result


# ---------------------------------------------------------------------
# 5. Run analyses separately for delta 15N and delta 13C
# ---------------------------------------------------------------------
res_d15n = run_rm_anova(df, "d15N")
res_d13c = run_rm_anova(df, "d13C")


# ---------------------------------------------------------------------
# 6. Post hoc pairwise comparisons for date, if needed
# ---------------------------------------------------------------------
# These are useful when the date effect is significant.
posthoc_d15n_date = pg.pairwise_tests(
    data=df,
    dv="d15N",
    within="date",
    subject="subject",
    padjust="bonf",
    effsize="hedges",
)

posthoc_d13c_date = pg.pairwise_tests(
    data=df,
    dv="d13C",
    within="date",
    subject="subject",
    padjust="bonf",
    effsize="hedges",
)


# ---------------------------------------------------------------------
# 7. Save output
# ---------------------------------------------------------------------
res_d15n.to_csv(OUTPUT_CSV_D15N, index=False)
res_d13c.to_csv(OUTPUT_CSV_D13C, index=False)

with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="cleaned_data", index=False)
    res_d15n.to_excel(writer, sheet_name="RM_ANOVA_d15N", index=False)
    res_d13c.to_excel(writer, sheet_name="RM_ANOVA_d13C", index=False)
    posthoc_d15n_date.to_excel(writer, sheet_name="posthoc_d15N_date", index=False)
    posthoc_d13c_date.to_excel(writer, sheet_name="posthoc_d13C_date", index=False)

print("\nAnalysis complete.")
print(f"Saved: {OUTPUT_CSV_D15N}")
print(f"Saved: {OUTPUT_CSV_D13C}")
print(f"Saved: {OUTPUT_EXCEL}")
