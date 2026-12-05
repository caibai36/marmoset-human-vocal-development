#!/usr/bin/env Rscript
# Co-adaptation linear mixed model with infant-level cluster bootstrap
# (Section 4.1; Methods "Co-adaptation linear mixed model").
#
#   distance ~ condition * direction + age + (1 + condition | infant) + (1 | vocal_type)
#
# fitted per species (lme4, REML). Reported per direction: the response - baseline contrast
# (emmeans), its asymptotic z-test p-value on the full data, and a 95% percentile CI from
# 500 cluster-bootstrap replicates that resample infants with replacement.
#
# Run from figure/:  Rscript adaptation_lmm.R
# Input : stat/coadaptation_events.csv
# Output: out/adaptation_lmm/
#   lmm_contrasts.csv             estimate, SE, z, p, bootstrap CI, model counts per species x direction
#   lmm_bootstrap_replicates.csv  every replicate: resampled infants, model used, both estimates
#   lmm_model_summaries.txt       lme4 summaries of the two full-data fits
#
# The full bootstrap takes several hours; set N_BOOT <- 20 for a quick test.

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(readr)
  library(lme4); library(lmerTest); library(emmeans)
})

root    <- "."                                      # run from figure/
out_dir <- file.path(root, "out", "adaptation_lmm")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

N_BOOT     <- 500
COMPARE_WITH_PAPER <- FALSE                           # FALSE: skip the final comparison table
SEED       <- 42
MIN_TYPE_N <- 5                                      # drop vocal types with < 5 events
AGE        <- c(human = "age_months", marmoset = "age_weeks")
DIRECTION  <- c(infant_adapts = "forward", parents_adapt = "reverse")
# Fit with the original infant ids so that factor levels, and hence the optimizer path,
# are identical to the published analysis (1-5 = sa ma sk mk kk; A-F = booth_generation).
INFANT_ID  <- c("1" = "sa", "2" = "ma", "3" = "sk", "4" = "mk", "5" = "kk",
                "A" = "b1_f1", "B" = "b2_f1", "C" = "b4_f1", "D" = "b1_f2", "E" = "b2_f2", "F" = "b4_f2")

full_formula     <- distance ~ condition * direction + age + (1 + condition | family) + (1 | call_type)
intercept_only_f <- distance ~ condition * direction + age + (1 | family) + (1 | call_type)

# ---------------------------------------------------------------- data
events <- read_csv(file.path(root, "stat", "coadaptation_events.csv"), na = "",
                   col_types = cols(species = "c", family = "c", direction = "c",
                                    vocal_type = "c", .default = col_double()))

events_for <- function(sp) {
  d <- events %>% filter(species == sp)
  if ("lmm_order" %in% names(d) && !anyNA(d$lmm_order)) d <- arrange(d, lmm_order)
  d %>%
    transmute(family = factor(unname(INFANT_ID[family])),
              call_type = factor(vocal_type),
              age = .data[[AGE[[sp]]]],
              direction = factor(unname(DIRECTION[direction]), levels = c("forward", "reverse")),
              baseline_distance = baseline_tsne_euclidean,
              imitation_distance = response_tsne_euclidean) %>%
    filter(!is.na(baseline_distance), !is.na(imitation_distance)) %>%
    group_by(call_type) %>% filter(n() >= MIN_TYPE_N) %>% ungroup() %>%
    mutate(call_type = droplevels(call_type))
}

to_long <- function(df) {
  df %>%
    pivot_longer(c(baseline_distance, imitation_distance), names_to = "condition", values_to = "distance") %>%
    mutate(condition = factor(recode(condition, baseline_distance = "baseline",
                                     imitation_distance = "response"),
                              levels = c("baseline", "response")))
}

# ---------------------------------------------------------------- model
fit_model <- function(df, allow_fallback = TRUE) {
  m <- tryCatch({
    fit <- suppressMessages(suppressWarnings(
      lmer(full_formula, data = df, REML = TRUE, control = lmerControl(optimizer = "bobyqa"))))
    if (isSingular(fit, tol = 1e-4)) stop("singular")
    list(fit = fit, used = "slope")
  }, error = function(e) NULL)
  if (is.null(m) && allow_fallback) {
    m <- tryCatch({
      fit <- suppressMessages(suppressWarnings(
        lmer(intercept_only_f, data = df, REML = TRUE, control = lmerControl(optimizer = "bobyqa"))))
      list(fit = fit, used = "intercept_only")
    }, error = function(e) NULL)
  }
  m
}

response_minus_baseline <- function(fit) {     # one row per direction: forward, reverse
  emm <- suppressMessages(emmeans(fit, ~ condition | direction))
  as.data.frame(contrast(emm, method = "revpairwise"))
}

cluster_bootstrap <- function(long_df, n_boot = N_BOOT) {
  fams <- unique(long_df$family)
  reps <- vector("list", n_boot)
  for (i in seq_len(n_boot)) {
    sampled <- sample(fams, length(fams), replace = TRUE)
    boot_df <- do.call(rbind, lapply(seq_along(sampled), function(k) {
      d <- long_df[long_df$family == sampled[k], ]
      d$family <- factor(paste0(d$family, "_boot", k))
      d
    }))
    m <- fit_model(boot_df)
    est <- if (is.null(m)) NULL else tryCatch(
      suppressMessages(suppressWarnings(response_minus_baseline(m$fit)$estimate)), error = function(e) NULL)
    reps[[i]] <- data.frame(replicate = i, infants = paste(sampled, collapse = " "),
                            model_used = if (is.null(m)) "failed" else m$used,
                            est_forward = if (is.null(est)) NA else est[1],
                            est_reverse = if (is.null(est)) NA else est[2])
    if (i %% 25 == 0) cat(sprintf("  ...%d/%d bootstrap replicates\n", i, n_boot))
  }
  bind_rows(reps)
}

# ---------------------------------------------------------------- run
set.seed(SEED)                                   # one stream: human replicates, then marmoset
results <- list(); replicates <- list(); fits <- list()

for (sp in c("human", "marmoset")) {
  wide <- events_for(sp)
  long <- to_long(wide)
  cat(sprintf("\n=== %s: %s events (%d infants, %d vocal types) ===\n", sp,
              format(nrow(wide), big.mark = ","), nlevels(wide$family), nlevels(wide$call_type)))

  # point estimate and p on the full data (asymptotic z-test, as in lmm_test.R)
  m0 <- fit_model(long, allow_fallback = FALSE)
  if (is.null(m0)) stop(sp, ": the full random-slope model failed on the full data")
  fits[[sp]] <- m0$fit
  point <- response_minus_baseline(m0$fit)
  cat("  model used: slope\n")
  print(point[, c("direction", "estimate", "SE", "z.ratio", "p.value")])

  # infant-level cluster bootstrap (estimates only; df method does not affect them)
  emm_options(lmer.df = "asymptotic")
  boot <- cluster_bootstrap(long)
  emm_options(lmer.df = NULL)
  ok <- boot$model_used != "failed" & !is.na(boot$est_forward)
  ci <- sapply(c("est_forward", "est_reverse"),
               function(col) quantile(boot[[col]][ok], c(.025, .975), names = FALSE))
  cat("\n  Model type used per replicate:\n")
  print(table(boot$model_used))
  cat("\n  95% cluster-bootstrap CI (percentile):\n")
  print(`dimnames<-`(t(ci), list(as.character(point$direction), c("2.5%", "97.5%"))))

  replicates[[sp]] <- mutate(boot, species = sp, .before = 1)
  results[[sp]] <- data.frame(
    species = sp,
    direction = names(DIRECTION)[match(as.character(point$direction), DIRECTION)],
    n_events = nrow(wide),
    estimate = point$estimate, SE = point$SE, z = point$z.ratio, p = point$p.value,
    ci_lo = ci[1, ], ci_hi = ci[2, ],
    boot_slope = sum(boot$model_used == "slope"),
    boot_intercept_only = sum(boot$model_used == "intercept_only"),
    boot_failed = sum(!ok))
}

contrasts <- bind_rows(results)
write_csv(contrasts, file.path(out_dir, "lmm_contrasts.csv"))
write_csv(bind_rows(replicates) %>%
            rename(est_infant_adapts = est_forward, est_parents_adapt = est_reverse),
          file.path(out_dir, "lmm_bootstrap_replicates.csv"))
sink(file.path(out_dir, "lmm_model_summaries.txt"))
for (sp in names(fits)) { cat(sprintf("=== %s ===\n", sp)); print(summary(fits[[sp]])); cat("\n\n") }
sink()

# ---------------------------------------------------------------- compare with the paper
if (COMPARE_WITH_PAPER) {
  paper <- data.frame(species = rep(c("human", "marmoset"), each = 2),
                      direction = rep(names(DIRECTION), 2),
                      beta = c(-12.8, -5.1, -15.4, -18.1),
                      ci_lo = c(-18.2, -8.6, -29.9, -31.6), ci_hi = c(-6.0, -1.6, -3.6, -6.4))
  cmp <- merge(contrasts, paper, by = c("species", "direction"), suffixes = c("", "_paper"))
  cmp$matches <- round(cmp$estimate, 1) == cmp$beta &
                 round(cmp$ci_lo, 1) == cmp$ci_lo_paper & round(cmp$ci_hi, 1) == cmp$ci_hi_paper
  cat("\n=== Results (paper: human n = 64,822; marmoset n = 143,101; slope fits 404 / 469) ===\n")
  print(cmp[, c("species", "direction", "n_events", "estimate", "p", "ci_lo", "ci_hi",
                "boot_slope", "beta", "ci_lo_paper", "ci_hi_paper", "matches")], digits = 4)
}
cat(sprintf("\nsaved to %s\n", out_dir))
