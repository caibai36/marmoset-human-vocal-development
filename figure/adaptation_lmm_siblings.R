#!/usr/bin/env Rscript
# Sensitivity test: co-adaptation LMM with sibling structure (prints only, writes no files).
#
# Siblings share parents, so their events are not independent:
#   human    infants 1 (sa) + 2 (ma) are sisters, 3 (sk) + 4 (mk) are siblings, 5 (kk) is alone
#   marmoset each booth housed the same parents across generations:
#            A + D (booth 1), B + E (booth 2), C + F (booth 4)
#
# Models (lme4, REML), per species:
#   original : distance ~ condition * direction + age + (1 + condition | infant) + (1 | vocal_type)
#   siblings : distance ~ condition * direction + age + (1 + condition | parents)
#                        + (1 + condition | infant) + (1 | vocal_type)      # infants nested in parents
# If the parent-level slope is singular (likely with 3 parent groups) only a parent intercept is added;
# the version used is printed. A REML likelihood-ratio test compares it with the original model
# (same fixed effects). Optional: cluster bootstrap that resamples parent groups with all their infants.
#
# Run from figure/:  Rscript adaptation_lmm_siblings.R
# Input: stat/coadaptation_events.csv

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(readr); library(lme4); library(emmeans)
})

root <- "."                                         # run from figure/

RUN_BOOTSTRAP <- FALSE    # TRUE: cluster bootstrap over parent groups (slow; only 3 groups per species)
N_BOOT        <- 500
SEED          <- 42
MIN_TYPE_N    <- 5
AGE           <- c(human = "age_months", marmoset = "age_weeks")
PARENTS       <- c("1" = "P12", "2" = "P12", "3" = "P34", "4" = "P34", "5" = "P5",
                   "A" = "booth1", "D" = "booth1", "B" = "booth2", "E" = "booth2",
                   "C" = "booth4", "F" = "booth4")
# original infant ids: same factor levels as adaptation_lmm.R, so the original model matches it exactly
INFANT_ID     <- c("1" = "sa", "2" = "ma", "3" = "sk", "4" = "mk", "5" = "kk",
                   "A" = "b1_f1", "B" = "b2_f1", "C" = "b4_f1", "D" = "b1_f2", "E" = "b2_f2", "F" = "b4_f2")
CTRL          <- lmerControl(optimizer = "bobyqa")

ORIGINAL <- distance ~ condition * direction + age + (1 + condition | infant) + (1 | vocal_type)
# Tried in order; the first non-singular fit is used. The infant random slope of the original model is
# always kept, so the sibling model differs from the original only by the parent-group terms. If even the
# parent intercept is singular (parent variance ~ 0), that fit is reported and flagged: it then equals the
# original model, i.e. no clustering by parents is detectable beyond the infant level.
SIBLING_MODELS <- list(
  "slope | parents + slope | infant" =
    distance ~ condition * direction + age + (1 + condition | parents) + (1 + condition | infant) + (1 | vocal_type),
  "intercept | parents + slope | infant" =
    distance ~ condition * direction + age + (1 | parents) + (1 + condition | infant) + (1 | vocal_type)
)

# ---------------------------------------------------------------- data
events <- read_csv(file.path(root, "stat", "coadaptation_events.csv"), na = "",
                   col_types = cols(species = "c", family = "c", direction = "c",
                                    vocal_type = "c", .default = col_double()))

long_data <- function(sp) {
  d <- events %>% filter(species == sp)
  if ("lmm_order" %in% names(d) && !anyNA(d$lmm_order)) d <- arrange(d, lmm_order)
  d %>%
    transmute(label = family, infant = factor(unname(INFANT_ID[family])),
              parents = factor(unname(PARENTS[family])),
              vocal_type = factor(vocal_type), age = .data[[AGE[[sp]]]],
              direction = factor(direction, levels = c("infant_adapts", "parents_adapt")),
              baseline = baseline_tsne_euclidean, response = response_tsne_euclidean) %>%
    group_by(vocal_type) %>% filter(n() >= MIN_TYPE_N) %>% ungroup() %>%
    mutate(vocal_type = droplevels(vocal_type)) %>%
    pivot_longer(c(baseline, response), names_to = "condition", values_to = "distance") %>%
    mutate(condition = factor(condition, levels = c("baseline", "response")))
}

# ---------------------------------------------------------------- model helpers
fit <- function(formula, df) suppressMessages(suppressWarnings(lmer(formula, df, REML = TRUE, control = CTRL)))

fit_siblings <- function(df) {
  for (name in names(SIBLING_MODELS)) {
    m <- tryCatch(fit(SIBLING_MODELS[[name]], df), error = function(e) NULL)
    if (!is.null(m) && !isSingular(m, tol = 1e-4)) return(list(fit = m, used = name, singular = FALSE))
  }
  list(fit = m, used = name, singular = TRUE)    # last model, kept even if singular (flagged)
}

contrast_table <- function(m, df_method = "asymptotic") {
  emm <- suppressMessages(emmeans(m, ~ condition | direction, lmer.df = df_method))
  as.data.frame(contrast(emm, method = "revpairwise"))[, c("direction", "estimate", "SE", "z.ratio", "p.value")]
}

bootstrap_parents <- function(df, n_boot = N_BOOT) {
  groups <- unique(as.character(df$parents))
  est <- matrix(NA_real_, n_boot, 2, dimnames = list(NULL, c("infant_adapts", "parents_adapt")))
  used <- character(n_boot)
  for (i in seq_len(n_boot)) {
    draw <- sample(groups, length(groups), replace = TRUE)
    b <- bind_rows(lapply(seq_along(draw), function(k) {
      d <- df[df$parents == draw[k], ]
      d$parents <- paste0(d$parents, "_boot", k)                # each draw is a new parent group
      d$infant  <- paste0(d$infant, "_boot", k)                 # ... with its own infants
      d
    })) %>% mutate(parents = factor(parents), infant = factor(infant))
    m <- fit_siblings(b)
    used[i] <- if (m$singular) paste(m$used, "(singular)") else m$used
    e <- tryCatch(suppressWarnings(contrast_table(m$fit)$estimate), error = function(e) c(NA, NA))
    est[i, ] <- e
    if (i %% 25 == 0) cat(sprintf("  ...%d/%d bootstrap replicates\n", i, n_boot))
  }
  list(estimates = est, used = used)
}

# ---------------------------------------------------------------- run
set.seed(SEED)
for (sp in c("human", "marmoset")) {
  df <- long_data(sp)
  cat(sprintf("\n================ %s: %s events, %d infants in %d parent groups ================\n",
              sp, format(nrow(df) / 2, big.mark = ","), nlevels(df$infant), nlevels(df$parents)))
  print(df %>% distinct(parents, label) %>% arrange(label) %>% group_by(parents) %>%
          summarise(infants = paste(label, collapse = " ")) %>% as.data.frame(), row.names = FALSE)

  m0 <- fit(ORIGINAL, df)
  cat("\n--- original model (infant only) ---\n")
  print(contrast_table(m0))

  s <- fit_siblings(df)
  cat(sprintf("\n--- sibling model: %s%s ---\n", s$used, if (s$singular) "  [SINGULAR]" else ""))
  print(contrast_table(s$fit))
  cat("\n  Random-effect variances:\n")
  print(as.data.frame(VarCorr(s$fit))[, c("grp", "var1", "var2", "vcov", "sdcor")], digits = 4)

  cat("\n  REML likelihood-ratio test, sibling vs original model (same fixed effects):\n")
  print(anova(m0, s$fit, refit = FALSE))

  if (RUN_BOOTSTRAP) {
    cat(sprintf("\n--- cluster bootstrap over parent groups (%d reps) ---\n", N_BOOT))
    boot <- bootstrap_parents(df)
    cat("\n  Model used per replicate:\n"); print(table(boot$used))
    cat("\n  95% cluster-bootstrap CI (percentile):\n")
    print(t(apply(boot$estimates, 2, quantile, c(.025, .975), na.rm = TRUE)))
  }
}
