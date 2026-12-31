# Install and load necessary packages
# if (!require("emmeans")) install.packages("emmeans", dependencies = TRUE)
library(emmeans)
# if (!require("nlme")) install.packages("nlme", dependencies = TRUE)
library(nlme)

df <- read.csv("/Volumes/fishBase/docs/PhD-/right_away/summer_exp_2024/trophic interactions/data analysis/trophic_interactions.csv")

# Clean column names
names(df) <- trimws(names(df))  # remove any leading/trailing whitespace
names(df)[names(df) == "d_15N.14N"] <- "d15N"  # rename safely
names(df)[names(df) == "d_13C.12C"] <- "d13C"

# Ensure data is correctly formatted
df$treatment <- as.factor(df$treatment)
df$date <- as.factor(df$date)
df$tank <- interaction(df$treatment, df$organism)

# Function to run post hoc pairwise comparisons
run_posthoc <- function(df, response, label) {
  # Fit linear mixed model with repeated measures
  model <- lme(as.formula(paste(response, "~ treatment * date")), 
               random = ~1 | tank, data = df)
  
  # Pairwise comparisons by treatment within each date
  em_treatment <- emmeans(model, pairwise ~ treatment | date)
  
  # Pairwise comparisons by date within each treatment
  em_date <- emmeans(model, pairwise ~ date | treatment)
  
  # Return list of results
  return(list(
    model = model,
    emmeans_treatment = em_treatment,
    emmeans_date = em_date,
    label = label
  ))
}

# Run post hoc tests
posthoc_d15N <- run_posthoc(df, "d15N", "δ15N")
posthoc_d13C <- run_posthoc(df, "d13C", "δ13C")

# Load dplyr just in case (helps with binding named columns safely)
if (!require("dplyr")) install.packages("dplyr", dependencies = TRUE)
library(dplyr)

# Helper function to extract and label contrast results
extract_posthoc <- function(contrast_obj, isotope, effect) {
  df <- as.data.frame(contrast_obj)
  df$Isotope <- isotope
  df$Effect <- effect
  return(df)
}

# Safely extract and label each part
df_d15N_treatment <- extract_posthoc(posthoc_d15N$emmeans_treatment$contrasts, "δ15N", "Treatment|Date")
df_d15N_date      <- extract_posthoc(posthoc_d15N$emmeans_date$contrasts,      "δ15N", "Date|Treatment")
df_d13C_treatment <- extract_posthoc(posthoc_d13C$emmeans_treatment$contrasts, "δ13C", "Treatment|Date")
df_d13C_date      <- extract_posthoc(posthoc_d13C$emmeans_date$contrasts,      "δ13C", "Date|Treatment")

# Combine them with bind_rows (auto-matches columns)
posthoc_summary <- bind_rows(
  df_d15N_treatment,
  df_d15N_date,
  df_d13C_treatment,
  df_d13C_date
)

# Export to CSV
write.csv(
  posthoc_summary,
  "/Volumes/fishBase/docs/PhD-/right_away/summer_exp_2024/trophic interactions/data analysis/posthoc_all_contrasts_isotopes.csv",
  row.names = FALSE
)

# Optional: view structure
str(posthoc_summary)
