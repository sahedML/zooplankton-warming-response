# Install required packages
if (!require("emmeans")) install.packages("emmeans", dependencies = TRUE)
if (!require("ez")) install.packages("ez", dependencies = TRUE)
library(emmeans)

# Load and prepare the data
df <- read.csv("/Volumes/fishBase/population_dynamics_groped.csv")
names(df)[names(df) == "abundance..ind.L."] <- "abundance"
df$treatment <- as.factor(df$treatment)
df$date <- as.factor(df$date)
df$tanks <- as.factor(df$tanks)
df$category <- trimws(df$category)

# Subset for Copepods
df_cope <- subset(df, category == "Copepods")

# Repeated measures model for abundance
model_cope <- aov(abundance ~ treatment * date + Error(tanks/date), data = df_cope)

# Post hoc: Treatment effect within each date
emm <- emmeans(model_cope, ~ treatment | date)

# Pairwise comparisons with adjusted p-values
contrast_results <- contrast(emm, method = "pairwise", adjust = "bonferroni")
print(contrast_results)

# Plot estimated marginal means
plot(emm)
