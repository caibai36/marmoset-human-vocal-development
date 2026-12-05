#!/usr/bin/env Rscript
# Spline-based linear mixed models of the six vocal-circuit volumes (Methods 6.11.2).
#
#   volume ~ ns(age, df = 3) + sex + dataset + (1 + age | ID), REML
#
# Cohort: scans acquired at <= 50 months from participants with >= 2 scans within that
# window (52 participants, 117 scans).
# Input : exp/mri/r_tables_ge_2_scans/volume_by_system_6way.csv (FreeSurfer volumes per circuit)
# Output: exp/mri/spline_M3/

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(splines)
  library(dplyr)
  library(readr)
})

INPUT_DIR  <- "exp/mri/r_tables_ge_2_scans"
OUTPUT_DIR <- "exp/mri/spline_M3"

SPLINE_DF  <- 3
AGE_CUTOFF <- 50
MIN_SCANS_IN_WINDOW <- 2

cat(strrep("=", 80), "\n")
cat(sprintf("LMM ANALYSIS - 6 SYSTEMS - AGE <= %d MONTHS, WINDOW-LOCAL >= %d SCANS ONLY\n",
            AGE_CUTOFF, MIN_SCANS_IN_WINDOW))
cat(strrep("=", 80), "\n\n")

dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

# ===========================
# Load + restrict
# ===========================
cat("Loading data...\n")

volume_6way_full <- read_csv(
  file.path(INPUT_DIR, "volume_by_system_6way.csv"),
  show_col_types = FALSE
) %>%
  mutate(
    Sex = factor(gender),
    Dataset = factor(dataset),
    ID = factor(ID_base),
    System = factor(system_6way)
  )

n_subjects_full <- n_distinct(volume_6way_full$ID)

# Step 1: restrict to age <= 50 (inherited-cohort intermediate step)
volume_6way_le50 <- volume_6way_full %>% filter(age <= AGE_CUTOFF) %>% droplevels()
n_subjects_le50_inherited <- n_distinct(volume_6way_le50$ID)

# Step 2: window-local >=2 scans requirement. A "scan" here = a distinct
# (ID, age) pair -- each unique scan appears once per system (6 rows) in
# this long-format table, so distinct(ID, age) recovers the actual scan
# count without double-counting across systems.
scan_counts <- volume_6way_le50 %>%
  distinct(ID, age) %>%
  count(ID, name = "n_scans_in_window")

keep_ids <- scan_counts %>% filter(n_scans_in_window >= MIN_SCANS_IN_WINDOW) %>% pull(ID)

volume_6way <- volume_6way_le50 %>%
  filter(ID %in% keep_ids) %>%
  droplevels() %>%
  mutate(age_c = age - mean(age))

n_subjects_final <- n_distinct(volume_6way$ID)
n_scans_final <- volume_6way %>% distinct(ID, age) %>% nrow()

cat(sprintf("Full data: %d rows, %d subjects\n", nrow(volume_6way_full), n_subjects_full))
cat(sprintf("Step 1 -- age<=%d (inherited >=2-scans-overall cohort): %d subjects\n",
            AGE_CUTOFF, n_subjects_le50_inherited))
cat(sprintf("Step 2 -- window-local >=%d scans required: %d subjects, %d scans (%d rows per system)\n\n",
            MIN_SCANS_IN_WINDOW, n_subjects_final, n_scans_final, n_scans_final))

systems <- sort(unique(volume_6way$System))

# ===========================
# Helper: fit with random-slope -> random-intercept-only fallback
# ===========================
fit_with_fallback <- function(formula_full, formula_fallback, data, label) {
  m <- tryCatch(
    suppressMessages(suppressWarnings(lmer(formula_full, data = data, REML = TRUE))),
    error = function(e) NULL
  )
  used_fallback <- is.null(m) || isSingular(m, tol = 1e-4)
  if (used_fallback) {
    cat(sprintf("    [%s] singular/failed with random slopes -> random intercept only\n", label))
    m <- lmer(formula_fallback, data = data, REML = TRUE)
  }
  m
}

# ===========================
# Fit M1 / M2 / M3 per system
# ===========================
cat(strrep("=", 80), "\n")
cat("FITTING M1 (log_age) / M2 (log_age+age) / M3 (spline) PER SYSTEM\n")
cat(strrep("=", 80), "\n\n")

comparison_rows <- list()
coef_rows <- list()

for (sys in systems) {
  cat(strrep("-", 80), "\n")
  cat(sprintf("SYSTEM: %s\n", sys))
  cat(strrep("-", 80), "\n")

  sys_data <- volume_6way %>% filter(System == sys) %>% droplevels()
  cat(sprintf("  Observations: %d | Subjects: %d\n\n", nrow(sys_data), n_distinct(sys_data$ID)))

  m1 <- fit_with_fallback(
    volume ~ log_age + Sex + Dataset + (1 + log_age | ID),
    volume ~ log_age + Sex + Dataset + (1 | ID),
    sys_data, "M1"
  )

  m2 <- fit_with_fallback(
    volume ~ log_age + age_c + Sex + Dataset + (1 + log_age | ID),
    volume ~ log_age + age_c + Sex + Dataset + (1 | ID),
    sys_data, "M2"
  )

  m3 <- fit_with_fallback(
    as.formula(sprintf("volume ~ ns(age_c, df = %d) + Sex + Dataset + (1 + age_c | ID)", SPLINE_DF)),
    as.formula(sprintf("volume ~ ns(age_c, df = %d) + Sex + Dataset + (1 | ID)", SPLINE_DF)),
    sys_data, "M3"
  )

  m1_ml <- lmer(formula(m1), data = sys_data, REML = FALSE)
  m2_ml <- lmer(formula(m2), data = sys_data, REML = FALSE)
  m3_ml <- lmer(formula(m3), data = sys_data, REML = FALSE)

  lrt_12 <- tryCatch(anova(m1_ml, m2_ml), error = function(e) NULL)
  p_lrt_12 <- if (!is.null(lrt_12)) lrt_12$`Pr(>Chisq)`[2] else NA

  m3_anova <- tryCatch(anova(m3), error = function(e) NULL)
  spline_row <- if (!is.null(m3_anova)) {
    m3_anova[grepl("^ns\\(", rownames(m3_anova)), , drop = FALSE]
  } else NULL
  p_spline <- if (!is.null(spline_row) && nrow(spline_row) > 0) spline_row[1, "Pr(>F)"] else NA
  f_spline <- if (!is.null(spline_row) && nrow(spline_row) > 0) spline_row[1, "F value"] else NA

  s1 <- summary(m1); s2 <- summary(m2)

  cat("  M1 (log_age only):\n")
  cat(sprintf("    log_age: beta=%.2f, SE=%.2f, p=%.4g\n",
              s1$coefficients["log_age", "Estimate"],
              s1$coefficients["log_age", "Std. Error"],
              s1$coefficients["log_age", "Pr(>|t|)"]))
  cat(sprintf("    AIC(ML)=%.1f  BIC(ML)=%.1f\n\n", AIC(m1_ml), BIC(m1_ml)))

  cat("  M2 (log_age + age):\n")
  cat(sprintf("    log_age: beta=%.2f, SE=%.2f, p=%.4g\n",
              s2$coefficients["log_age", "Estimate"],
              s2$coefficients["log_age", "Std. Error"],
              s2$coefficients["log_age", "Pr(>|t|)"]))
  cat(sprintf("    age_c:   beta=%.2f, SE=%.2f, p=%.4g\n",
              s2$coefficients["age_c", "Estimate"],
              s2$coefficients["age_c", "Std. Error"],
              s2$coefficients["age_c", "Pr(>|t|)"]))
  cat(sprintf("    AIC(ML)=%.1f  BIC(ML)=%.1f\n", AIC(m2_ml), BIC(m2_ml)))
  cat(sprintf("    LRT vs M1: p=%s\n\n", ifelse(is.na(p_lrt_12), "NA", sprintf("%.4g", p_lrt_12))))

  cat(sprintf("  M3 (natural spline, df=%d):\n", SPLINE_DF))
  cat(sprintf("    Joint F-test for spline term: F=%s, p=%s\n",
              ifelse(is.na(f_spline), "NA", sprintf("%.2f", f_spline)),
              ifelse(is.na(p_spline), "NA", sprintf("%.4g", p_spline))))
  cat(sprintf("    AIC(ML)=%.1f  BIC(ML)=%.1f\n\n", AIC(m3_ml), BIC(m3_ml)))

  cat(sprintf("  Model ranking by AIC (ML): %s\n\n",
              paste(c("M1", "M2", "M3")[order(c(AIC(m1_ml), AIC(m2_ml), AIC(m3_ml)))], collapse = " < ")))

  comparison_rows[[as.character(sys)]] <- data.frame(
    system = as.character(sys),
    n_obs = nrow(sys_data),
    n_subjects = n_distinct(sys_data$ID),
    AIC_M1_log_age = AIC(m1_ml), BIC_M1_log_age = BIC(m1_ml),
    AIC_M2_log_age_plus_age = AIC(m2_ml), BIC_M2_log_age_plus_age = BIC(m2_ml),
    AIC_M3_spline = AIC(m3_ml), BIC_M3_spline = BIC(m3_ml),
    p_LRT_M1_vs_M2 = p_lrt_12,
    significant_age_addition = !is.na(p_lrt_12) & p_lrt_12 < 0.05,
    p_spline_term = p_spline,
    significant_spline = !is.na(p_spline) & p_spline < 0.05,
    best_model_by_AIC = c("M1_log_age", "M2_log_age_plus_age", "M3_spline")[
      which.min(c(AIC(m1_ml), AIC(m2_ml), AIC(m3_ml)))
    ]
  )

  coef_rows[[as.character(sys)]] <- bind_rows(
    data.frame(system = as.character(sys), model = "M1_log_age",
               parameter = rownames(s1$coefficients), s1$coefficients, row.names = NULL),
    data.frame(system = as.character(sys), model = "M2_log_age_plus_age",
               parameter = rownames(s2$coefficients), s2$coefficients, row.names = NULL)
  )
}

# ===========================
# Save
# ===========================
cat(strrep("=", 80), "\n")
cat("SAVING RESULTS\n")
cat(strrep("=", 80), "\n\n")

comparison_df <- bind_rows(comparison_rows) %>% arrange(p_LRT_M1_vs_M2)
print(comparison_df)

out1 <- file.path(OUTPUT_DIR, "spline_M3_analysis_6systems_le50mo_ge2scans_model_comparison.csv")
write_csv(comparison_df, out1)
cat(sprintf("\n✓ Model comparison saved: %s\n", out1))

coef_df <- bind_rows(coef_rows)
out2 <- file.path(OUTPUT_DIR, "spline_M3_analysis_6systems_le50mo_ge2scans_coefficients.csv")
write_csv(coef_df, out2)
cat(sprintf("✓ Coefficients (M1, M2) saved: %s\n", out2))

# ===========================
# Interpretation guide
# ===========================
cat("\n")
cat(strrep("=", 80), "\n")
cat("INTERPRETATION GUIDE\n")
cat(strrep("=", 80), "\n\n")

cat("This cohort (window-local >=2 scans) is stricter than the plain\n")
cat("<=50mo script's inherited cohort: every subject here has >=2 scans\n")
cat("WITHIN the <=50mo window, so every subject's random slope is informed\n")
cat("by an actual trajectory, not just a single point.\n\n")

cat("Compare against:\n")
cat("  - spline_M3_analysis_6systems_10years_model_comparison.csv (full range)\n")
cat("  - spline_M3_analysis_6systems_le50mo_model_comparison.csv (inherited <=50mo cohort)\n")
cat("If limbic_vocalization_subcortical's p_spline_term/AIC gap pattern is\n")
cat("similar across all three, the result isn't sensitive to cohort\n")
cat("definition. If it changes substantially here, the smaller/stricter\n")
cat("cohort (less power, but cleaner longitudinal signal) is telling you\n")
cat("something the noisier inherited cohort couldn't.\n\n")

cat("Systems where adding raw age significantly improved on log_age alone:\n")
sig <- comparison_df %>% filter(significant_age_addition)
if (nrow(sig) > 0) {
  for (i in seq_len(nrow(sig))) {
    cat(sprintf("  - %s: p=%.4g (best by AIC: %s)\n",
                sig$system[i], sig$p_LRT_M1_vs_M2[i], sig$best_model_by_AIC[i]))
  }
} else {
  cat("  None\n")
}

cat("\nModel preferred by AIC, per system:\n")
for (i in seq_len(nrow(comparison_df))) {
  cat(sprintf("  - %s: %s\n", comparison_df$system[i], comparison_df$best_model_by_AIC[i]))
}

cat("\n")
cat(strrep("=", 80), "\n")
cat("ANALYSIS COMPLETE\n")
cat(strrep("=", 80), "\n\n")

cat("Output files:\n")
cat("  1. spline_M3_analysis_6systems_le50mo_ge2scans_model_comparison.csv\n")
cat("  2. spline_M3_analysis_6systems_le50mo_ge2scans_coefficients.csv\n\n")

cat("Next step: run export_spline_M3_analysis_6_systems_le_50_months_ge_2_\n")
cat("scans.R to fit M3 again on this same window-local-ge2-scans cohort and\n")
cat("export its marginalized fitted trajectories directly to the figs\n")
cat("directory.\n\n")
cat(strrep("=", 80), "\n")
