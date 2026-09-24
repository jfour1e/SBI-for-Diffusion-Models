## Sensitivity of the marmoset group x stage RT interaction: refit after dropping
## small sessions (trial-count thresholds) and leaving out one animal at a time.
##
## Usage: Rscript scripts/behaviour_mixed_marmoset_sens.R

source("scripts/behaviour_mixed_common.R")
suppressPackageStartupMessages(library(parallel))
NCORE <- as.integer(Sys.getenv("NCORE", "8"))
STAGES <- c("100-0","90-10","80-20","70-30","60-40","randomProb")
d0 <- fread(file.path(OUT, "trials_marmoset.csv.gz"))
d0[, `:=`(group = factor(group, levels = c("WT","Shank3")),
          stage = factor(stage, levels = STAGES), animal = factor(animal),
          session = factor(session), engaged = factor(engaged, levels = c("FALSE","TRUE")))]
d0[, n_sess := .N, by = session]
RE <- "us(0 + stage | animal) + (1 | animal:session)"

inter_test <- function(dd, label) {
  f <- function(rhs) as.formula(paste("log_rt ~", rhs, "+", RE))
  ma <- glmmTMB(f("group + stage + engaged"), dd)
  mi <- glmmTMB(f("group * stage + engaged"), dd)
  okc <- isTRUE(ma$sdr$pdHess) && isTRUE(mi$sdr$pdHess) &&
         ma$fit$convergence == 0 && mi$fit$convergence == 0
  a <- anova(ma, mi); k <- nrow(a)
  data.table(subset = label, n_trials = nrow(dd), n_sessions = uniqueN(dd$session),
             n_animals = uniqueN(dd$animal), converged = okc,
             df = a[["Chi Df"]][k], chisq = a$Chisq[k], p = a$`Pr(>Chisq)`[k])
}

res <- list()
for (th in c(1, 16, 32, 64)) {
  lab <- sprintf("sessions with >= %d trials", th)
  res[[lab]] <- tm <- inter_test(d0[n_sess >= th], lab)
  cat(sprintf("%-32s chi2(%d)=%.2f p=%.3g conv=%s\n", lab, tm$df, tm$chisq, tm$p, tm$converged))
}
## leave-one-animal-out on the full data
loo <- rbindlist(mclapply(levels(d0$animal), function(a) {
  r <- try(inter_test(d0[animal != a], paste("drop", a)), silent = TRUE)
  if (inherits(r, "try-error")) NULL else r
}, mc.cores = NCORE, mc.preschedule = FALSE), fill = TRUE)
write_out(rbindlist(res, fill = TRUE), "marmoset_sens_trimming.csv")
write_out(loo, "marmoset_sens_leave1animal.csv")
cat("\nleave-one-animal-out: p range",
    signif(range(loo$p, na.rm = TRUE), 3), " max p =", signif(max(loo$p, na.rm=TRUE), 3),
    " n converged =", sum(loo$converged), "/", nrow(loo), "\n")
cat("\nDONE sens\n")
