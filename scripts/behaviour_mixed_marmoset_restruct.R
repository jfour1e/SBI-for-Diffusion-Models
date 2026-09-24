## Marmoset group tests under three by-animal random-effect structures:
## (1|animal), (1|animal) + diag(0+stage|animal), us(0+stage|animal).
##
## Usage: Rscript scripts/behaviour_mixed_marmoset_restruct.R

source("scripts/behaviour_mixed_common.R")
emm_options(msg.interaction = FALSE)
STAGES <- c("100-0", "90-10", "80-20", "70-30", "60-40", "randomProb")

d <- fread(file.path(OUT, "trials_marmoset.csv.gz"))
d[, `:=`(group = factor(group, levels = c("WT", "Shank3")),
         stage = factor(stage, levels = STAGES), animal = factor(animal),
         session = factor(session), engaged = factor(engaged, levels = c("FALSE","TRUE")))]
tm <- function(l, e) { t0 <- Sys.time(); r <- force(e)
  cat(sprintf("  [%s] %.1fs\n", l, as.numeric(difftime(Sys.time(), t0, units="secs")))); r }

STRUCT <- list(
  "A. (1|animal)"                         = "(1 | animal)",
  "B. (1|animal) + diag(0+stage|animal)"  = "(1 | animal) + diag(0 + stage | animal)",
  "C. us(0+stage|animal)"                 = "us(0 + stage | animal)")
NPAR <- c(1, 7, 21)

tests <- list(); ctr <- list(); fits <- list()
for (spec in list(list(y = "log_rt",  fam = gaussian(), tag = "M-RT",  sc = "log_rt"),
                  list(y = "correct", fam = binomial(), tag = "M-ACC", sc = "logit"))) {
  for (k in seq_along(STRUCT)) {
    sname <- names(STRUCT)[k]
    re <- paste(STRUCT[[k]], "+ (1 | animal:session)")
    f <- function(rhs) as.formula(sprintf("%s ~ %s + %s", spec$y, rhs, re))
    lab <- sprintf("%s | RE = %s", spec$tag, sname)
    m0 <- tm(paste(lab, "null"), glmmTMB(f("stage + engaged"), d, family = spec$fam))
    ma <- tm(paste(lab, "add"),  glmmTMB(f("group + stage + engaged"), d, family = spec$fam))
    mi <- tm(paste(lab, "int"),  glmmTMB(f("group * stage + engaged"), d, family = spec$fam))

    conv <- function(m) isTRUE(m$sdr$pdHess) && m$fit$convergence == 0
    fits[[length(fits) + 1]] <- data.table(
      outcome = spec$tag, RE_structure = sname, n_animal_var_params = NPAR[k],
      converged_null = conv(m0), converged_add = conv(ma), converged_int = conv(mi),
      AIC_null = AIC(m0), AIC_add = AIC(ma), AIC_int = AIC(mi))
    if (!(conv(m0) && conv(ma) && conv(mi))) {
      cat("  !! degenerate fit at", lab, "- tests skipped\n"); next
    }
    tests[[paste(lab, "main")]]  <- lrt(m0, ma, sprintf("%s: group main effect (1 df)", lab))
    tests[[paste(lab, "inter")]] <- lrt(ma, mi, sprintf("%s: group x stage interaction (5 df)", lab))
    tests[[paste(lab, "joint")]] <- lrt(m0, mi, sprintf("%s: group + group:stage jointly (6 df)", lab))

    ga <- glmmTMB::fixef(ma)$cond; Va <- as.matrix(vcov(ma)$cond)
    i <- which(names(ga) == "groupShank3")
    ctr[[paste(lab, "add")]] <- data.table(
      outcome = spec$tag, RE_structure = sname, scale = spec$sc,
      quantity = "group main effect (stage-additive model)",
      estimate = ga[i], se = sqrt(Va[i, i]),
      ci_lo = ga[i] - 1.96 * sqrt(Va[i, i]), ci_hi = ga[i] + 1.96 * sqrt(Va[i, i]),
      z = ga[i] / sqrt(Va[i, i]), p = 2 * pnorm(-abs(ga[i] / sqrt(Va[i, i]))))
    ps <- as.data.table(summary(contrast(emmeans(mi, ~ group | stage), "revpairwise"),
                                infer = c(TRUE, TRUE)))
    ctr[[paste(lab, "stage")]] <- data.table(
      outcome = spec$tag, RE_structure = sname, scale = spec$sc,
      quantity = paste("Shank3 - WT at stage", ps$stage),
      estimate = ps$estimate, se = ps$SE, ci_lo = ps$asymp.LCL, ci_hi = ps$asymp.UCL,
      z = ps$z.ratio, p = ps$p.value)
  }
}

write_out(rbindlist(fits, fill = TRUE),  "marmoset_restruct_fits.csv")
write_out(rbindlist(tests, fill = TRUE), "marmoset_restruct_tests.csv")
write_out(rbindlist(ctr, fill = TRUE),   "marmoset_restruct_contrasts.csv")
cat("\nDONE restruct\n")
