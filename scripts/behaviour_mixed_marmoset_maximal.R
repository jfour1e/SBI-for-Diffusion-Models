## Marmoset group x stage tests with by-animal random stage slopes.
##
## Usage: Rscript scripts/behaviour_mixed_marmoset_maximal.R

source("scripts/behaviour_mixed_common.R")
emm_options(lmerTest.limit = 1e7, pbkrtest.limit = 0, msg.interaction = FALSE)
STAGES <- c("100-0", "90-10", "80-20", "70-30", "60-40", "randomProb")

d <- fread(file.path(OUT, "trials_marmoset.csv.gz"))
d[, `:=`(group = factor(group, levels = c("WT", "Shank3")),
         stage = factor(stage, levels = STAGES), animal = factor(animal),
         session = factor(session), engaged = factor(engaged, levels = c("FALSE","TRUE")))]

tm <- function(l, e) { t0 <- Sys.time(); r <- force(e)
  cat(sprintf("  [%s] %.1fs\n", l, as.numeric(difftime(Sys.time(), t0, units="secs")))); r }

RE_MAX <- "diag(0 + stage | animal) + (1 | animal:session)"
tests <- list(); ctr <- list(); fx <- list()

for (spec in list(list(y = "log_rt",  fam = gaussian(), tag = "M-RT",  sc = "log_rt"),
                  list(y = "correct", fam = binomial(), tag = "M-ACC", sc = "logit"))) {
  f <- function(rhs) as.formula(sprintf("%s ~ %s + %s", spec$y, rhs, RE_MAX))
  m_null <- tm(paste(spec$tag, "null"), glmmTMB(f("stage + engaged"), d, family = spec$fam))
  m_add  <- tm(paste(spec$tag, "add"),  glmmTMB(f("group + stage + engaged"), d, family = spec$fam))
  m_int  <- tm(paste(spec$tag, "int"),  glmmTMB(f("group * stage + engaged"), d, family = spec$fam))

  tests[[paste0(spec$tag, "_joint")]] <- lrt(m_null, m_int,
    sprintf("%s [MAXIMAL RE]: group + group:stage jointly (6 df)", spec$tag))
  tests[[paste0(spec$tag, "_main")]] <- lrt(m_null, m_add,
    sprintf("%s [MAXIMAL RE]: group main effect, stage-additive (1 df)", spec$tag))
  tests[[paste0(spec$tag, "_inter")]] <- lrt(m_add, m_int,
    sprintf("%s [MAXIMAL RE]: group x stage interaction (5 df)", spec$tag))

  fx[[spec$tag]] <- tidy_glmmTMB(m_int,
    sprintf("%s [MAXIMAL RE]: %s ~ group*stage + engaged + diag(0+stage|animal) + (1|animal:session)",
            spec$tag, spec$y),
    method = sprintf("%s, Wald z", if (spec$y == "correct") "binomial GLMM (Laplace)" else "LMM via glmmTMB (ML)"))
  ctr[[spec$tag]] <- cbind(model = paste(spec$tag, "[MAXIMAL RE]"), scale = spec$sc,
    as.data.table(summary(contrast(emmeans(m_int, ~ group | stage), "revpairwise"),
                          infer = c(TRUE, TRUE))))
  ctr[[paste0(spec$tag, "_pool")]] <- cbind(model = paste(spec$tag, "[MAXIMAL RE]"),
    scale = spec$sc,
    as.data.table(summary(contrast(emmeans(m_int, ~ group), "revpairwise"),
                          infer = c(TRUE, TRUE)))[, stage := "POOLED (unweighted mean)"])
  cat(sprintf("%s converged=%s pdHess=%s\n", spec$tag, m_int$fit$convergence,
              isTRUE(m_int$sdr$pdHess)))
}

write_out(rbindlist(tests, fill = TRUE), "marmoset_maximal_tests.csv")
write_out(rbindlist(ctr, fill = TRUE),   "marmoset_maximal_contrasts.csv")
write_out(rbindlist(fx, fill = TRUE),    "marmoset_maximal_fixed_effects.csv")
cat("\nDONE maximal\n")
