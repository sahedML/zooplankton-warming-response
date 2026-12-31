# Load required package
if (!require("ez")) install.packages("ez", dependencies = TRUE)
library(ez)

# Load and clean data
df <- read.csv("/Volumes/fishBase/population_dynamics_groped.csv")
names(df)[names(df) == "abundance..ind.L."] <- "abundance"
names(df)[names(df) == "biomass..µg.L."] <- "biomass"



# Check structure
df$treatment <- as.factor(df$treatment)
df$date <- as.factor(df$date)
df$tanks <- as.factor(df$tanks)
df$category <- trimws(df$category)

# Function to run repeated measures ANOVA safely
run_anova <- function(data_subset, colname, category, metric) {
  if (!colname %in% names(data_subset)) stop(paste("Column", colname, "not found in data."))
  if (nrow(data_subset) == 0) stop(paste("No data for category", category))
  
  df_temp <- data_subset[, c("treatment", "date", "tanks", colname)]
  names(df_temp)[4] <- "dv"
  
  result <- ezANOVA(
    data = df_temp,
    dv = dv,
    wid = tanks,
    within = .(date),
    between = .(treatment),
    type = 3,
    detailed = TRUE
  )
  
  df_result <- as.data.frame(result$ANOVA)
  df_result$Category <- category
  df_result$Metric <- metric
  return(df_result)
}

# Run ANOVAs
anova_results <- list(
  run_anova(subset(df, category == "Cladocera"), "abundance", "Cladocera", "Abundance"),
  run_anova(subset(df, category == "Cladocera"), "biomass", "Cladocera", "Biomass"),
  run_anova(subset(df, category == "Copepods"), "abundance", "Copepods", "Abundance"),
  run_anova(subset(df, category == "Copepods"), "biomass", "Copepods", "Biomass")
)

# Combine and save
all_anova <- do.call(rbind, anova_results)
write.csv(all_anova, "/Volumes/fishBase/repeated_measures_anova_summary.csv", row.names = FALSE)
print(all_anova)
