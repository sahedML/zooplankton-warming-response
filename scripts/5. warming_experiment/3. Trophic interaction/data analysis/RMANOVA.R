# Load required package
# if (!require("ez")) install.packages("ez", dependencies = TRUE)
library(ez)

# Load and clean data
df <- read.csv("/Volumes/fishBase/docs/PhD-/right_away/summer_exp_2024/trophic interactions/data analysis/trophic_interactions.csv")

# Clean column names
names(df) <- trimws(names(df))  # remove any leading/trailing whitespace
names(df)[names(df) == "d_15N.14N"] <- "d15N"  # rename safely
names(df)[names(df) == "d_13C.12C"] <- "d13C"

# Check that renaming worked
print(names(df))

# Convert columns to appropriate types
df$treatment <- as.factor(df$treatment)
df$date <- as.factor(df$date)

# Create a tank identifier — assuming each treatment-organism combo = a replicate
df$tank <- interaction(df$treatment, df$organism)

# Define function to run repeated measures ANOVA
run_isotope_anova <- function(data, isotope_col, isotope_label) {
  if (!isotope_col %in% names(data)) stop(paste("Column", isotope_col, "not found."))
  
  df_temp <- data[, c("treatment", "date", "tank", isotope_col)]
  names(df_temp)[4] <- "dv"
  
  result <- ezANOVA(
    data = df_temp,
    dv = dv,
    wid = tank,
    within = .(date),
    between = .(treatment),
    type = 3,
    detailed = TRUE
  )
  
  df_result <- as.data.frame(result$ANOVA)
  df_result$Isotope <- isotope_label
  return(df_result)
}

# Run ANOVA for both isotopes
anova_d15N <- run_isotope_anova(df, "d15N", "δ15N")
anova_d13C <- run_isotope_anova(df, "d13C", "δ13C")

# Combine and save results
all_anova <- rbind(anova_d15N, anova_d13C)
write.csv(all_anova, "/Volumes/fishBase/docs/PhD-/right_away/summer_exp_2024/trophic interactions/data analysis//isotope_repeated_measures_anova_summary.csv", row.names = FALSE)

# Print results
print(all_anova)
