## Human behavioural group differences: trial-level binomial GLMM for accuracy and
## LMM for log RT, with dv = |pR - pL| (per-trial evidence strength) as a covariate.
##
## Usage: Rscript scripts/behaviour_mixed_human.R

source("scripts/behaviour_mixed_common.R")

d <- fread(file.path(OUT, "trials_human.csv.gz"))
d[, group := factor(group, levels = c("TD", "ASD", "PMS"))]   # TD reference
d[, subject := factor(subject)]
## dv centred at its mean and scaled per 0.1 dv
DVBAR <- mean(d$dv)
d[, dv_c := (dv - DVBAR) / 0.1]
cat(sprintf("n=%d trials, %d subjects, mean dv=%.4f\n", nrow(d), uniqueN(d$subject), DVBAR))
print(d[, .(n = .N, subjects = uniqueN(subject), acc = mean(correct),
            mlogrt = mean(log_rt)), by = group])

emm_options(lmerTest.limit = 1e6, pbkrtest.limit = 1e6)
fx <- list(); tests <- list(); vcs <- list()

## =========================== ACCURACY: binomial GLMM ========================
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
a0  <- glmer(correct ~ 1 + (1 | subject), d, binomial, control = ctrl)
a1  <- glmer(correct ~ group + (1 | subject), d, binomial, control = ctrl)
a2  <- glmer(correct ~ group * dv_c + (1 | subject), d, binomial, control = ctrl)
a2s <- glmer(correct ~ group * dv_c + (1 + dv_c | subject), d, binomial, control = ctrl)

fx$a1 <- tidy_glmmTMB_like <- {
  co <- summary(a1)$coefficients
  data.table(model = "H-ACC: correct ~ group + (1|subject)", term = rownames(co),
             estimate = co[, 1], se = co[, 2], ci_lo = co[, 1] - 1.96 * co[, 2],
             ci_hi = co[, 1] + 1.96 * co[, 2], statistic = co[, 3], df = NA_real_,
             p = co[, 4], method = "binomial GLMM (Laplace), Wald z")
}
co <- summary(a2s)$coefficients
fx$a2s <- data.table(model = "H-ACC-DV: correct ~ group*dv + (dv|subject)",
                     term = rownames(co), estimate = co[, 1], se = co[, 2],
                     ci_lo = co[, 1] - 1.96 * co[, 2], ci_hi = co[, 1] + 1.96 * co[, 2],
                     statistic = co[, 3], df = NA_real_, p = co[, 4],
                     method = "binomial GLMM (Laplace), Wald z")

tests$a_grp   <- lrt(a0, a1, "H-ACC: group (2 df) | random intercept")
tests$a_int   <- lrt(glmer(correct ~ group + dv_c + (1 | subject), d, binomial,
                           control = ctrl), a2, "H-ACC: group x dv interaction (2 df)")
tests$a_slope <- lrt(a2, a2s, "H-ACC: by-subject random slope on dv (2 df)")
vcs$a1 <- vc_table(a1, "H-ACC a1"); vcs$a2s <- vc_table(a2s, "H-ACC a2s")

## emmeans: group contrasts on the logit scale + as probabilities
em_a <- emmeans(a1, ~ group)
ct_a <- as.data.table(summary(contrast(em_a, "trt.vs.ctrl", ref = 1),
                              infer = c(TRUE, TRUE)))

## =========================== LOG RT: LMM ====================================
r0  <- lmer(log_rt ~ 1 + (1 | subject), d, REML = TRUE)
r1  <- lmer(log_rt ~ group + (1 | subject), d, REML = TRUE)
r2  <- lmer(log_rt ~ group * dv_c + (1 | subject), d, REML = TRUE)
r2s <- lmer(log_rt ~ group * dv_c + (1 + dv_c | subject), d, REML = TRUE)

fx$r1  <- tidy_lmerTest(r1,  "H-RT: log_rt ~ group + (1|subject)")
fx$r2s <- tidy_lmerTest(r2s, "H-RT-DV: log_rt ~ group*dv + (dv|subject)")

tests$r_grp <- lrt(update(r0, REML = FALSE), update(r1, REML = FALSE),
                   "H-RT: group (2 df) | random intercept")
tests$r_int <- lrt(update(lmer(log_rt ~ group + dv_c + (1 | subject), d), REML = FALSE),
                   update(r2, REML = FALSE), "H-RT: group x dv interaction (2 df)")
tests$r_slope <- lrt(update(r2, REML = FALSE), update(r2s, REML = FALSE),
                     "H-RT: by-subject random slope on dv (2 df)")
vcs$r1 <- vc_table(r1, "H-RT r1"); vcs$r2s <- vc_table(r2s, "H-RT r2s")

## Kenward-Roger and Satterthwaite contrasts for the RT group effect
kr <- as.data.table(summary(emmeans(r1, ~ group, lmer.df = "kenward-roger")))
ct_r_kr <- as.data.table(summary(contrast(emmeans(r1, ~ group, lmer.df = "kenward-roger"),
                                          "trt.vs.ctrl", ref = 1),
                                 infer = c(TRUE, TRUE)))
ct_r_sat <- as.data.table(summary(contrast(emmeans(r1, ~ group, lmer.df = "satterthwaite"),
                                           "trt.vs.ctrl", ref = 1),
                                  infer = c(TRUE, TRUE)))

## CR2 cluster-robust (on subject) OLS
ols_r <- lm(log_rt ~ group, d)
cr_r  <- as.data.table(conf_int(ols_r, vcov = "CR2", cluster = d$subject, test = "Satterthwaite"))
cr_r[, term := rownames(coef_test(ols_r, vcov = "CR2", cluster = d$subject))]
cr_rp <- as.data.table(coef_test(ols_r, vcov = "CR2", cluster = d$subject,
                                 test = "Satterthwaite"))

## =================== DISPERSION / location-scale (human) ====================
## Residual SD by group via dispformula, and between-subject SD by group via
## diag(0 + group | subject).
ls0 <- glmmTMB(log_rt ~ group * dv_c + (1 | subject), data = d)
ls1 <- glmmTMB(log_rt ~ group * dv_c + (1 | subject), dispformula = ~group, data = d)
ls2 <- glmmTMB(log_rt ~ group * dv_c + diag(0 + group | subject),
               dispformula = ~group, data = d)
fx$ls1_disp <- tidy_glmmTMB(ls1, "H-DISP: residual log-SD ~ group", comp = "disp",
                            method = "glmmTMB dispformula (log residual SD), Wald z")
tests$disp_resid <- lrt(ls0, ls1, "H-DISP: residual SD differs by group (2 df)")
vcs$ls2 <- data.table(model = "H-DISP ls2 between-subject SD by group",
                      grp = "subject", var1 = names(glmmTMB::VarCorr(ls2)$cond$subject[1, ]),
                      sdcor = sqrt(diag(glmmTMB::VarCorr(ls2)$cond$subject)))
ls_sd <- glmmTMB_logsd(ls2, "H-DISP ls2")

## between-subject SD of the accuracy logit, by group (binomial GLMM analogue)
lsa0 <- glmmTMB(correct ~ group * dv_c + (1 | subject), d, binomial)
lsa1 <- glmmTMB(correct ~ group * dv_c + diag(0 + group | subject), d, binomial)
tests$disp_acc <- lrt(lsa0, lsa1,
                      "H-DISP: between-subject SD of accuracy logit differs by group (2 df)")
lsa_sd <- glmmTMB_logsd(lsa1, "H-DISP-ACC lsa1")

## =================== per-subject aggregated t-tests ===================
u <- d[, .(n = .N, accuracy = mean(correct), mean_log_rt = mean(log_rt),
           sd_log_rt = sd(log_rt)), by = .(subject, group)]
agg <- rbindlist(lapply(c("ASD", "PMS"), function(g) rbindlist(lapply(
  c("accuracy", "mean_log_rt"), function(s) {
    tt <- t.test(u[group == g][[s]], u[group == "TD"][[s]])
    data.table(statistic_name = s, group = g, delta = -diff(tt$estimate),
               ## t.test(x=grp, y=TD): estimate/conf.int are already grp - TD
               ci_lo = tt$conf.int[1], ci_hi = tt$conf.int[2],
               t = tt$statistic, df = tt$parameter, p = tt$p.value,
               method = "Welch t-test on per-subject means (the WEAK test)")
  }))))

write_out(rbindlist(fx, fill = TRUE), "human_fixed_effects.csv")
write_out(rbindlist(tests, fill = TRUE), "human_tests.csv")
write_out(rbindlist(vcs, fill = TRUE), "human_varcomp.csv")
write_out(rbindlist(list(
  cbind(scale = "logit(accuracy)", ct_a),
  cbind(scale = "log_rt (Satterthwaite)", ct_r_sat),
  cbind(scale = "log_rt (Kenward-Roger)", ct_r_kr)), fill = TRUE),
  "human_contrasts.csv")
write_out(cbind(cr_r, p_CR2 = cr_rp$p_Satt), "human_rt_cluster_robust.csv")
write_out(agg, "human_aggregated_ttests.csv")
write_out(rbindlist(list(ls_sd, lsa_sd), fill = TRUE), "human_dispersion_logsd.csv")

cat("\n===== singular / convergence =====\n")
for (nm in c("a1", "a2", "a2s", "r1", "r2", "r2s")) {
  m <- get(nm)
  cat(nm, "singular:", isSingular(m),
      "| optimizer msgs:", paste(m@optinfo$conv$lme4$messages, collapse = "; "), "\n")
}
for (nm in c("ls0", "ls1", "ls2")) {
  m <- get(nm)
  cat(nm, "glmmTMB convergence:", m$fit$convergence, m$sdr$pdHess, "\n")
}
saveRDS(list(a1 = a1, a2s = a2s, r1 = r1, r2s = r2s, ls1 = ls1, ls2 = ls2),
        file.path(OUT, "human_models.rds"))
cat("\nDONE human\n")
