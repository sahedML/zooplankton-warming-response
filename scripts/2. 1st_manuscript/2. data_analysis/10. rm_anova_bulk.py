#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Mixed / Repeated-Measures ANOVA for TOTAL ABUNDANCE and TOTAL BIOMASS

Design:
- Within-subject factor: date  repeated across weeks for the same tank
- Between-subject factor: treatment  Ambient/Warm/Hot
- Subject: tank nested within treatment  unique ID = treatment + tank

Outputs:
- mixed_anova_total_abundance.csv
- tukey_date_total_abundance.csv
- mixed_anova_total_biomass.csv
- tukey_date_total_biomass.csv

Author: Sahed Ahmed Palash / ChatGPT
"""

import os
import pandas as pd

try:
    import pingouin as pg
except ImportError as e:
    raise ImportError(
        "pingouin is required for this script. Install with:\n"
        "pip install pingouin"
    ) from e

try:
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
except ImportError as e:
    raise ImportError(
        "statsmodels is required for Tukey HSD. Install with:\n"
        "pip install statsmodels"
    ) from e


# ============================================================
# USER SETTINGS
# ============================================================

DATA_PATH = "/Users/copepods/fishBase/PhD/1. Ongoing/1st manuscript/1. data/2. df_total_abundance_biomass.csv"

OUTPUT_DIR = "/Users/copepods/fishBase/PhD/1. Ongoing/1st manuscript/2. script"

WITHIN = "date"
BETWEEN = "treatment"
TANK_COL = "tanks"

# Response variables to analyze
RESPONSE_VARIABLES = {
    "total_abundance": "Total Abundance",
    "total_biomass": "Total Biomass"
}


# ============================================================
# FUNCTIONS
# ============================================================


def check_required_columns(df, required_cols):
    """Check whether all required columns exist in the dataframe."""
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}\n"
            f"Found columns: {list(df.columns)}"
        )


def prepare_data(df, dv):
    """Clean data and create subject ID for repeated-measures ANOVA."""
    required = [dv, WITHIN, BETWEEN, TANK_COL]
    check_required_columns(df, required)

    d = df.dropna(subset=required).copy()

    # Create unique subject ID: tank nested within treatment
    d["subject"] = d[BETWEEN].astype(str) + "_" + d[TANK_COL].astype(str)

    # Convert grouping variables to string/categorical-like format
    d[WITHIN] = d[WITHIN].astype(str)
    d[BETWEEN] = d[BETWEEN].astype(str)
    d["subject"] = d["subject"].astype(str)

    return d


def sanity_check_repeated_measures(df_prepared):
    """Check whether each subject has the same number of repeated dates."""
    rep_counts = df_prepared.groupby("subject")[WITHIN].nunique()

    if rep_counts.nunique() != 1:
        print("\nWARNING: Unbalanced repeated measures across subjects detected.")
        print(rep_counts.sort_values())
        print(
            "Mixed ANOVA assumes balanced repeated measures. "
            "Consider a mixed-effects model if needed.\n"
        )


def run_mixed_anova(df_prepared, dv):
    """Run mixed ANOVA using pingouin."""
    aov = pg.mixed_anova(
        data=df_prepared,
        dv=dv,
        within=WITHIN,
        between=BETWEEN,
        subject="subject",
        effsize="np2"
    )
    return aov


def run_tukey_date(df_prepared, dv):
    """Run Tukey HSD post hoc test among dates."""
    tukey = pairwise_tukeyhsd(
        endog=df_prepared[dv],
        groups=df_prepared[WITHIN],
        alpha=0.05
    )

    tukey_df = pd.DataFrame(
        data=tukey.summary().data[1:],
        columns=tukey.summary().data[0]
    )

    return tukey, tukey_df


def analyze_response_variable(df, dv, label):
    """Run full ANOVA + post hoc workflow for one response variable."""
    print("\n" + "=" * 70)
    print(f"Running analysis for: {label} ({dv})")
    print("=" * 70)

    df_prepared = prepare_data(df, dv)
    sanity_check_repeated_measures(df_prepared)

    # Mixed ANOVA
    aov = run_mixed_anova(df_prepared, dv)
    print("\nMixed ANOVA:")
    print(aov.to_string(index=False))

    aov_output = os.path.join(OUTPUT_DIR, f"mixed_anova_{dv}.csv")
    aov.to_csv(aov_output, index=False)
    print(f"\nSaved ANOVA result: {aov_output}")

    # Tukey HSD post hoc for date
    tukey, tukey_df = run_tukey_date(df_prepared, dv)
    print("\nTukey HSD post hoc test for date:")
    print(tukey)

    tukey_output = os.path.join(OUTPUT_DIR, f"tukey_date_{dv}.csv")
    tukey_df.to_csv(tukey_output, index=False)
    print(f"\nSaved Tukey result: {tukey_output}")

    return aov, tukey_df


# ============================================================
# MAIN SCRIPT
# ============================================================


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    all_anova_results = []
    all_tukey_results = []

    for dv, label in RESPONSE_VARIABLES.items():
        aov, tukey_df = analyze_response_variable(df, dv, label)

        aov.insert(0, "response_variable", dv)
        tukey_df.insert(0, "response_variable", dv)

        all_anova_results.append(aov)
        all_tukey_results.append(tukey_df)

    # Combined output files for easier manuscript/statistical reporting
    combined_anova = pd.concat(all_anova_results, ignore_index=True)
    combined_tukey = pd.concat(all_tukey_results, ignore_index=True)

    combined_anova_path = os.path.join(OUTPUT_DIR, "mixed_anova_abundance_biomass_combined.csv")
    combined_tukey_path = os.path.join(OUTPUT_DIR, "tukey_date_abundance_biomass_combined.csv")

    combined_anova.to_csv(combined_anova_path, index=False)
    combined_tukey.to_csv(combined_tukey_path, index=False)

    print("\n" + "=" * 70)
    print("All analyses completed.")
    print(f"Combined ANOVA saved: {combined_anova_path}")
    print(f"Combined Tukey saved: {combined_tukey_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
