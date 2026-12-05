#!/usr/bin/env Rscript
# Export monthly fitted vocal-circuit growth curves (months 1-50) from the spline LMMs,
# marginalized over sex and dataset (Methods 6.11.3). Same cohort as
# run_spline_M3_analysis_6_systems_le_50_months_ge_2_scans.R. The exported curves are
# clustered in figure/fig3_stage_alignment.ipynb (stat/mri_ours_t1_vocal_circuit.csv).
# Input : exp/mri/r_tables_ge_2_scans/volume_by_system_6way.csv
# Output: exp/mri/spline_M3/

suppressPackageStartupMessages({
  library(lme4)
  library(splines)
  library(dplyr)
  library(readr)
})

INPUT_DIR  <- "exp/mri/r_tables_ge_2_scans"
OUTPUT_DIR <- "exp/mri/spline_M3"

SPLINE_DF  <- 3
AGE_CUTOFF <- 50
MIN_SCANS_IN_WINDOW <- 2
AGE_GRID   <- seq(1, AGE_CUTOFF, by = 1)

cat(strrep("=", 80), "\n")
cat(sprintf("EXPORTING M3 (SPLINE) FITTED TRAJECTORIES - AGE <= %d MONTHS, WINDOW-LOCAL >= %d SCANS ONLY\n",
            AGE_CUTOFF, MIN_SCANS_IN_WINDOW))
cat(strrep("=", 80), "\n\n")

dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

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

volume_6way_le50 <- volume_6way_full %>% filter(age <= AGE_CUTOFF) %>% droplevels()

scan_counts <- volume_6way_le50 %>%
  distinct(ID, age) %>%
  count(ID, name = "n_scans_in_window")
keep_ids <- scan_counts %>% filter(n_scans_in_window >= MIN_SCANS_IN_WINDOW) %>% pull(ID)

volume_6way <- volume_6way_le50 %>%
  filter(ID %in% keep_ids) %>%
  droplevels()

systems        <- sort(unique(volume_6way$System))
sex_levels     <- levels(volume_6way$Sex)
dataset_levels <- levels(volume_6way$Dataset)

n_scans_final <- volume_6way %>% distinct(ID, age) %>% nrow()
cat(sprintf("Cohort: %d subjects, %d scans (%d systems)\n", n_distinct(volume_6way$ID),
            n_scans_final, length(systems)))
cat(sprintf("Output directory: %s\n\n", OUTPUT_DIR))

fit_spline_model <- function(sys_data) {
  m <- tryCatch({
    lmer(
      as.formula(sprintf("volume ~ ns(age_c, df = %d) + Sex + Dataset + (1 + age_c | ID)", SPLINE_DF)),
      data = sys_data, REML = TRUE
    )
  }, error = function(e) NULL)

  use_fallback <- is.null(m) || (!is.null(m) && isSingular(m, tol = 1e-4))
  if (use_fallback) {
    m <- lmer(
      as.formula(sprintf("volume ~ ns(age_c, df = %d) + Sex + Dataset + (1 | ID)", SPLINE_DF)),
      data = sys_data, REML = TRUE
    )
  }
  m
}

predict_marginal <- function(model, sys_data, ages, age_mean, sex_fixed = NULL) {
  sexes_to_avg <- if (is.null(sex_fixed)) sex_levels else sex_fixed

  grid <- expand.grid(
    age_c = ages - age_mean,
    Sex = factor(sexes_to_avg, levels = sex_levels),
    Dataset = factor(dataset_levels, levels = dataset_levels)
  )
  grid$age <- grid$age_c + age_mean
  grid$ID <- factor(levels(sys_data$ID)[1], levels = levels(sys_data$ID))

  grid$fitted_row <- predict(model, newdata = grid, re.form = NA) # Use fixed effect

  tt <- delete.response(attr(model.frame(model), "terms"))
  Xmat <- model.matrix(tt, data = grid)

  beta <- fixef(model)
  Vb   <- vcov(model)
  common <- intersect(colnames(Xmat), names(beta))
  Xmat <- Xmat[, common, drop = FALSE]
  beta <- beta[common]
  Vb   <- as.matrix(Vb)[common, common, drop = FALSE]

  fitted_check <- as.vector(Xmat %*% beta)
  max_diff <- max(abs(fitted_check - grid$fitted_row))
  if (max_diff > 1e-6) {
    warning(sprintf(
      "predict() vs Xmat%%*%%beta mismatch (max diff = %.4g) -- design matrix may be wrong",
      max_diff
    ))
  }

  # Marginalizing with equal weight
  unique_ages <- sort(unique(grid$age))
  out <- lapply(unique_ages, function(a) {
    idx <- which(grid$age == a)
    xbar <- colMeans(Xmat[idx, , drop = FALSE])
    fitted_val <- as.numeric(xbar %*% beta)
    se_val <- as.numeric(sqrt(max(xbar %*% Vb %*% xbar, 0)))
    data.frame(age = a, fitted = fitted_val, se = se_val)
  })
  bind_rows(out)
}

all_traj <- list()

for (sys in systems) {
  cat(sprintf("Fitting + predicting: %s\n", sys))
  sys_data <- volume_6way %>% filter(System == sys) %>% droplevels()
  age_mean <- mean(sys_data$age)
  sys_data$age_c <- sys_data$age - age_mean

  m <- fit_spline_model(sys_data)

  traj_all <- predict_marginal(m, sys_data, AGE_GRID, age_mean, sex_fixed = NULL) %>% mutate(group = "all")
  traj_f   <- predict_marginal(m, sys_data, AGE_GRID, age_mean, sex_fixed = "F")  %>% mutate(group = "F")
  traj_m   <- predict_marginal(m, sys_data, AGE_GRID, age_mean, sex_fixed = "M")  %>% mutate(group = "M")

  all_traj[[as.character(sys)]] <- bind_rows(traj_all, traj_f, traj_m) %>%
    mutate(system = as.character(sys))
}

fitted_df <- bind_rows(all_traj) %>%
  select(system, group, age, fitted, se) %>%
  arrange(system, group, age)

out <- file.path(OUTPUT_DIR, "spline_M3_analysis_6systems_le50mo_ge2scans_fitted_trajectories.csv")
write_csv(fitted_df, out)

cat(sprintf("\n✓ Fitted trajectories saved directly to: %s\n", out))
cat(sprintf("  Rows: %d (%d systems x 3 groups x %d ages)\n",
            nrow(fitted_df), length(systems), length(AGE_GRID)))
cat("  Columns: system, group [all/F/M], age, fitted, se\n")
cat(strrep("=", 80), "\n")
