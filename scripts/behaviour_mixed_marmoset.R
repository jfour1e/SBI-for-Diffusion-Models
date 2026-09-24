## Marmoset behavioural group differences: trial-level mixed models with
## (1|animal) + (1|animal:session). Accuracy: binomial GLMM (glmmTMB); log RT: LMM
## (lmerTest, Satterthwaite). Per-stage Shank3 - WT contrasts plus a pooled contrast.
##
## Usage: Rscript scripts/behaviour_mixed_marmoset.R

source("scripts/behaviour_mixed_common.R")
## Satterthwaite ddf only (Kenward-Roger disabled).
emm_options(lmerTest.limit = 1e7, pbkrtest.limit = 0, msg.interaction = FALSE)

STAGES <- c("100-0", "90-10", "80-20", "70-30", "60-40", "randomProb")
d <- fread(file.path(OUT, "trials_marmoset.csv.gz"))
d[, `:=`(group   = factor(group, levels = c("WT", "Shank3")),
         stage   = factor(stage, levels = STAGES),
         animal  = factor(animal),
         session = factor(session),
         engaged = factor(engaged, levels = c("FALSE", "TRUE")),
         sex     = factor(sex))]
cat(sprintf("n=%d trials, %d animals, %d sessions\n",
            nrow(d), uniqueN(d$animal), uniqueN(d$session)))
print(d[, .(sessions = uniqueN(session), animals = uniqueN(animal), trials = .N,
            acc = mean(correct), mlogrt = mean(log_rt)), by = .(stage, group)][order(stage, group)])

fx <- list(); tests <- list(); vcs <- list(); ctr <- list(); dsp <- list()
RE  <- "(1 | animal) + (1 | animal:session)"
LC  <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
tm  <- function(lbl, expr) { t0 <- Sys.time(); r <- force(expr)
  cat(sprintf("  [%s] %.1fs\n", lbl, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  r }

## ---- accuracy: binomial GLMM ----
cat("\n--- accuracy GLMM ---\n")
fA <- function(rhs) as.formula(paste("correct ~", rhs, "+", RE))
a_null <- tm("a_null", glmmTMB(fA("stage + engaged"), d, binomial))
a_add  <- tm("a_add",  glmmTMB(fA("group + stage + engaged"), d, binomial))
a_int  <- tm("a_int",  glmmTMB(fA("group * stage + engaged"), d, binomial))
a_noeng<- tm("a_noeng",glmmTMB(fA("group * stage"), d, binomial))
a_sex  <- tm("a_sex",  glmmTMB(fA("group * stage + engaged + sex"), d, binomial))

fx$a_int   <- tidy_glmmTMB(a_int, "M-ACC (primary): correct ~ group*stage + engaged + (1|animal/session)",
                           method = "binomial GLMM (Laplace), Wald z")
fx$a_noeng <- tidy_glmmTMB(a_noeng, "M-ACC (no engaged): correct ~ group*stage + (1|animal/session)",
                           method = "binomial GLMM (Laplace), Wald z")
fx$a_sex   <- tidy_glmmTMB(a_sex, "M-ACC (+sex): correct ~ group*stage + engaged + sex + (1|animal/session)",
                           method = "binomial GLMM (Laplace), Wald z")
tests$a_joint <- lrt(a_null, a_int, "M-ACC: group + group:stage jointly (6 df)")
tests$a_main  <- lrt(a_null, a_add, "M-ACC: group main effect, stage-additive (1 df)")
tests$a_inter <- lrt(a_add,  a_int, "M-ACC: group x stage interaction (5 df)")
vcs$a_int <- vc_table(a_int, "M-ACC a_int")

## per-stage Shank3 - WT contrasts + pooled (unweighted mean)
ea <- emmeans(a_int, ~ group | stage)
ctr$a_stage <- cbind(model = "M-ACC", scale = "logit",
  as.data.table(summary(contrast(ea, "revpairwise"), infer = c(TRUE, TRUE))))
ctr$a_pool <- cbind(model = "M-ACC", scale = "logit",
  as.data.table(summary(contrast(emmeans(a_int, ~ group), "revpairwise"),
                        infer = c(TRUE, TRUE)))[, stage := "POOLED (unweighted mean)"])
## probability-scale marginal means
ctr$a_prob <- cbind(model = "M-ACC", scale = "probability (marginal means)",
  as.data.table(summary(emmeans(a_int, ~ group | stage, type = "response"))))

write_out(rbindlist(fx, fill = TRUE), "marmoset_fixed_effects.csv")
write_out(rbindlist(tests, fill = TRUE), "marmoset_tests.csv")
write_out(rbindlist(ctr, fill = TRUE), "marmoset_contrasts.csv")

## ---- log RT: LMM ----
cat("\n--- log RT LMM ---\n")
fR <- function(rhs) as.formula(paste("log_rt ~", rhs, "+", RE))
r_null <- tm("r_null", lmer(fR("stage + engaged"), d, REML = TRUE, control = LC))
r_add  <- tm("r_add",  lmer(fR("group + stage + engaged"), d, REML = TRUE, control = LC))
r_int  <- tm("r_int",  lmer(fR("group * stage + engaged"), d, REML = TRUE, control = LC))
r_noeng<- tm("r_noeng",lmer(fR("group * stage"), d, REML = TRUE, control = LC))
r_sex  <- tm("r_sex",  lmer(fR("group * stage + engaged + sex"), d, REML = TRUE, control = LC))

fx$r_int   <- tidy_lmerTest(r_int,   "M-RT (primary): log_rt ~ group*stage + engaged + (1|animal/session)")
fx$r_noeng <- tidy_lmerTest(r_noeng, "M-RT (no engaged): log_rt ~ group*stage + (1|animal/session)")
fx$r_sex   <- tidy_lmerTest(r_sex,   "M-RT (+sex): log_rt ~ group*stage + engaged + sex + (1|animal/session)")
tests$r_joint <- lrt(tm("ml0", update(r_null, REML = FALSE)), tm("ml3", update(r_int, REML = FALSE)),
                     "M-RT: group + group:stage jointly (6 df)")
tests$r_main  <- lrt(update(r_null, REML = FALSE), update(r_add, REML = FALSE),
                     "M-RT: group main effect, stage-additive (1 df)")
tests$r_inter <- lrt(update(r_add, REML = FALSE), update(r_int, REML = FALSE),
                     "M-RT: group x stage interaction (5 df)")
## type-III F test for the interaction, Satterthwaite ddf
tests_anova <- cbind(model = "M-RT (primary)",
                     term = rownames(anova(r_int)), as.data.table(anova(r_int)))

vcs$r_int <- vc_table(r_int, "M-RT r_int")
er <- emmeans(r_int, ~ group | stage, lmer.df = "satterthwaite")
ctr$r_stage <- cbind(model = "M-RT", scale = "log_rt",
  as.data.table(summary(contrast(er, "revpairwise"), infer = c(TRUE, TRUE))))
ctr$r_pool <- cbind(model = "M-RT", scale = "log_rt",
  as.data.table(summary(contrast(emmeans(r_int, ~ group, lmer.df = "satterthwaite"),
                                 "revpairwise"), infer = c(TRUE, TRUE)))[
                                   , stage := "POOLED (unweighted mean)"])

write_out(rbindlist(fx, fill = TRUE), "marmoset_fixed_effects.csv")
write_out(rbindlist(tests, fill = TRUE), "marmoset_tests.csv")
write_out(rbindlist(ctr, fill = TRUE), "marmoset_contrasts.csv")
write_out(tests_anova, "marmoset_rt_anova_typeIII.csv")

## ---- by-animal random slope on stage (glmmTMB diag/us) ----
##   base -> diag  = 5 df (one animal intercept -> six stage-specific animal SDs)
##   diag -> us    = 15 df (adding the 15 correlations)
cat("\n--- random slope on stage ---\n")
RE_S <- "(1 | animal:session)"
ladder <- function(outcome, fam) {
  f <- function(re) as.formula(sprintf("%s ~ group * stage + engaged + %s + %s",
                                       outcome, re, RE_S))
  b <- tm(paste(outcome, "base"), glmmTMB(f("(1 | animal)"), d, family = fam))
  g <- tm(paste(outcome, "diag"), glmmTMB(f("diag(0 + stage | animal)"), d, family = fam))
  u <- tm(paste(outcome, "us"),   glmmTMB(f("us(0 + stage | animal)"), d, family = fam))
  list(base = b, diag = g, us = u)
}
LR <- ladder("log_rt", gaussian()); LA <- ladder("correct", binomial())

tests$r_slope_diag <- lrt(LR$base, LR$diag, "M-RT: by-animal stage slope, diagonal (5 df)")
tests$r_slope_us   <- lrt(LR$diag, LR$us,   "M-RT: by-animal stage slope, unstructured correlations (15 df)")
tests$a_slope_diag <- lrt(LA$base, LA$diag, "M-ACC: by-animal stage slope, diagonal (5 df)")
tests$a_slope_us   <- lrt(LA$diag, LA$us,   "M-ACC: by-animal stage slope, unstructured correlations (15 df)")

ok <- function(m) isTRUE(m$sdr$pdHess) && m$fit$convergence == 0
slope_fits <- data.table(
  outcome = rep(c("log RT", "accuracy"), each = 3),
  structure = rep(c("(1|animal) base", "diag(0+stage|animal)", "us(0+stage|animal)"), 2),
  n_animal_var_params = rep(c(1, 6, 21), 2),
  converged_pdHess = c(ok(LR$base), ok(LR$diag), ok(LR$us),
                       ok(LA$base), ok(LA$diag), ok(LA$us)),
  AIC = c(AIC(LR$base), AIC(LR$diag), AIC(LR$us),
          AIC(LA$base), AIC(LA$diag), AIC(LA$us)),
  BIC = c(BIC(LR$base), BIC(LR$diag), BIC(LR$us),
          BIC(LA$base), BIC(LA$diag), BIC(LA$us)))
vcs$r_diag <- vc_table(LR$diag, "M-RT diag(0+stage|animal)")
vcs$a_diag <- vc_table(LA$diag, "M-ACC diag(0+stage|animal)")

## per-stage contrasts under the diag random-slope model
ctr$r_stage_slope <- cbind(model = "M-RT (diag stage|animal)", scale = "log_rt",
  as.data.table(summary(contrast(emmeans(LR$diag, ~ group | stage), "revpairwise"),
                        infer = c(TRUE, TRUE))))
ctr$a_stage_slope <- cbind(model = "M-ACC (diag stage|animal)", scale = "logit",
  as.data.table(summary(contrast(emmeans(LA$diag, ~ group | stage), "revpairwise"),
                        infer = c(TRUE, TRUE))))
write_out(slope_fits, "marmoset_randomslope_fits.csv")
write_out(rbindlist(ctr, fill = TRUE), "marmoset_contrasts.csv")
write_out(rbindlist(tests, fill = TRUE), "marmoset_tests.csv")

## ---- dispersion: location-scale mixed model ----
## diag(0 + group | .) gives one random-effect SD per group; each rung adds one
## variance parameter (1 df LRT).
cat("\n--- dispersion / location-scale ---\n")
LOC <- "group * stage + engaged"
L0 <- tm("L0", glmmTMB(as.formula(paste("log_rt ~", LOC, "+", RE)), d))
L1 <- tm("L1", glmmTMB(as.formula(paste("log_rt ~", LOC, "+", RE)), d, dispformula = ~group))
L2 <- tm("L2", glmmTMB(as.formula(paste("log_rt ~", LOC,
             "+ (1|animal) + diag(0 + group | animal:session)")), d, dispformula = ~group))
L3 <- tm("L3", glmmTMB(as.formula(paste("log_rt ~", LOC,
             "+ diag(0 + group | animal) + diag(0 + group | animal:session)")), d,
             dispformula = ~group))
tests$d_resid <- lrt(L0, L1, "M-DISP RT: residual (within-session) SD differs by group (1 df)")
tests$d_sess  <- lrt(L1, L2, "M-DISP RT: between-session within-animal SD differs by group (1 df)")
tests$d_anim  <- lrt(L2, L3, "M-DISP RT: between-animal SD differs by group (1 df)")
dsp$rt_resid  <- tidy_glmmTMB(L3, "M-DISP RT: residual log-SD ~ group", comp = "disp",
                              method = "glmmTMB dispformula (log residual SD), Wald z")
dsp$rt_re     <- glmmTMB_logsd(L3, "M-DISP RT: random-effect log-SDs by group")

A0 <- tm("A0", glmmTMB(as.formula(paste("correct ~", LOC, "+", RE)), d, binomial))
A1 <- tm("A1", glmmTMB(as.formula(paste("correct ~", LOC,
             "+ (1|animal) + diag(0 + group | animal:session)")), d, binomial))
A2 <- tm("A2", glmmTMB(as.formula(paste("correct ~", LOC,
             "+ diag(0 + group | animal) + diag(0 + group | animal:session)")), d, binomial))
tests$d_acc_sess <- lrt(A0, A1,
  "M-DISP ACC: between-session within-animal SD of accuracy logit differs by group (1 df)")
tests$d_acc_anim <- lrt(A1, A2,
  "M-DISP ACC: between-animal SD of accuracy logit differs by group (1 df)")
dsp$acc_re <- glmmTMB_logsd(A2, "M-DISP ACC: random-effect log-SDs by group")

## SD ratios (Shank3/WT) are computed from this table by scripts/behaviour_mixed_ratios.R.

## ---- aggregated unit-mean t-tests, for comparison ----
u <- d[, .(n = .N, accuracy = mean(correct), mean_log_rt = mean(log_rt),
           sd_log_rt = sd(log_rt)), by = .(session, animal, group, stage)]
wt_test <- function(x, y, lbl, stat, stg) {
  if (length(x) < 2 || length(y) < 2) return(NULL)
  tt <- t.test(x, y)
  data.table(stage = stg, statistic_name = stat, level = lbl,
             delta = as.numeric(diff(rev(tt$estimate))),
             ci_lo = tt$conf.int[1], ci_hi = tt$conf.int[2],
             t = tt$statistic, df = tt$parameter, p = tt$p.value)
}
agg <- rbindlist(lapply(c(STAGES, "POOLED"), function(stg) {
  us <- if (stg == "POOLED") u else u[stage == stg]
  am <- us[, .(accuracy = mean(accuracy), mean_log_rt = mean(mean_log_rt)),
           by = .(animal, group)]
  rbindlist(lapply(c("accuracy", "mean_log_rt"), function(s) rbindlist(list(
    wt_test(us[group == "Shank3"][[s]], us[group == "WT"][[s]], "session mean", s, stg),
    wt_test(am[group == "Shank3"][[s]], am[group == "WT"][[s]], "animal mean", s, stg)
  ), fill = TRUE)), fill = TRUE)
}), fill = TRUE)
agg[, method := "Welch t-test on unweighted unit means (the WEAK test)"]

## ---- write ----
write_out(rbindlist(fx, fill = TRUE),    "marmoset_fixed_effects.csv")
write_out(rbindlist(tests, fill = TRUE), "marmoset_tests.csv")
write_out(tests_anova,                   "marmoset_rt_anova_typeIII.csv")
write_out(rbindlist(vcs, fill = TRUE),   "marmoset_varcomp.csv")
write_out(rbindlist(ctr, fill = TRUE),   "marmoset_contrasts.csv")
write_out(rbindlist(dsp[c("rt_resid", "rt_re", "acc_re")], fill = TRUE),
                                         "marmoset_dispersion_logsd.csv")
write_out(agg,                           "marmoset_aggregated_ttests.csv")

cat("\n===== convergence =====\n")
for (nm in c("a_null","a_add","a_int","a_noeng","a_sex","A0","A1","A2",
             "L0","L1","L2","L3")) {
  m <- get(nm)
  cat(sprintf("%-8s glmmTMB conv=%s pdHess=%s\n", nm, m$fit$convergence,
              isTRUE(m$sdr$pdHess)))
}
for (nm in c("r_null","r_add","r_int","r_noeng","r_sex")) {
  m <- get(nm)
  cat(sprintf("%-8s lmer singular=%s msgs=%s\n", nm, isSingular(m),
              paste(m@optinfo$conv$lme4$messages, collapse = "; ")))
}
cat("\nDONE marmoset\n")
