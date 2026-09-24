## Effect sizes for the marmoset group x difficulty log-RT interaction under
## us(0 + stage | animal) + (1 | animal:session): interaction coefficients,
## difference-of-differences, a linear trend over the five deterministic stages,
## and the by-animal stage correlation matrix.
##
## Usage: Rscript scripts/behaviour_mixed_marmoset_effectsize.R

source("scripts/behaviour_mixed_common.R")
emm_options(msg.interaction = FALSE)
STAGES <- c("100-0", "90-10", "80-20", "70-30", "60-40", "randomProb")

d <- fread(file.path(OUT, "trials_marmoset.csv.gz"))
d[, `:=`(group = factor(group, levels = c("WT", "Shank3")),
         stage = factor(stage, levels = STAGES), animal = factor(animal),
         session = factor(session), engaged = factor(engaged, levels = c("FALSE","TRUE")))]
RE <- "us(0 + stage | animal) + (1 | animal:session)"
out <- list()

m <- glmmTMB(as.formula(paste("log_rt ~ group * stage + engaged +", RE)), d)
cat("converged:", m$fit$convergence, "pdHess:", isTRUE(m$sdr$pdHess), "\n")

## 1. interaction coefficients
b <- glmmTMB::fixef(m)$cond; V <- as.matrix(vcov(m)$cond)
ii <- grep("^groupShank3:stage", names(b))
out$coef <- data.table(
  quantity = paste0("interaction: (Shank3-WT at ", sub(".*stage", "", names(b)[ii]),
                    ") - (Shank3-WT at 100-0)"),
  estimate = b[ii], se = sqrt(diag(V)[ii]),
  ci_lo = b[ii] - 1.96 * sqrt(diag(V)[ii]), ci_hi = b[ii] + 1.96 * sqrt(diag(V)[ii]),
  z = b[ii] / sqrt(diag(V)[ii]), p = 2 * pnorm(-abs(b[ii] / sqrt(diag(V)[ii]))))

## 2. difference-of-differences, easiest-relative vs hardest-relative
lincom <- function(L, label) {
  e <- sum(L * b); s <- sqrt(as.numeric(t(L) %*% V %*% L))
  data.table(quantity = label, estimate = e, se = s, ci_lo = e - 1.96 * s,
             ci_hi = e + 1.96 * s, z = e / s, p = 2 * pnorm(-abs(e / s)))
}
mk <- function(stg) { L <- numeric(length(b)); names(L) <- names(b)
  if (stg != "100-0") L[paste0("groupShank3:stage", stg)] <- 1; L }
out$dod <- rbindlist(list(
  lincom(mk("90-10") - mk("60-40"),      "(Shank3-WT at 90-10) - (Shank3-WT at 60-40)"),
  lincom(mk("90-10") - mk("randomProb"), "(Shank3-WT at 90-10) - (Shank3-WT at randomProb)"),
  lincom(mk("100-0") - mk("60-40"),      "(Shank3-WT at 100-0) - (Shank3-WT at 60-40)")))

## 3. linear trend against p_success (5 deterministic stages); weights = centred p_success
det <- c("100-0", "90-10", "80-20", "70-30", "60-40")
ps  <- c(1.00, 0.90, 0.80, 0.70, 0.60)
w   <- ps - mean(ps); w <- w / sum(w^2)          # OLS slope weights
L <- Reduce(`+`, Map(function(s, wi) wi * mk(s), det, w))
out$trend <- lincom(L, paste("LINEAR TREND of the Shank3-WT log-RT difference per +1",
                             "in p_success (5 deterministic stages)"))
out$trend10 <- lincom(L * 0.1, "same trend, per +0.10 in p_success")

## accuracy-logit trend
ma <- glmmTMB(correct ~ group * stage + engaged +
              (1 | animal) + diag(0 + stage | animal) + (1 | animal:session),
              d, binomial)
ba <- glmmTMB::fixef(ma)$cond; Va <- as.matrix(vcov(ma)$cond)
mka <- function(stg) { L <- numeric(length(ba)); names(L) <- names(ba)
  if (stg != "100-0") L[paste0("groupShank3:stage", stg)] <- 1; L }
La <- Reduce(`+`, Map(function(s, wi) wi * mka(s), det, w))
ea <- sum(La * ba); sa <- sqrt(as.numeric(t(La) %*% Va %*% La))
out$trend_acc <- data.table(
  quantity = "LINEAR TREND of the Shank3-WT accuracy-logit difference per +1 in p_success",
  estimate = ea, se = sa, ci_lo = ea - 1.96 * sa, ci_hi = ea + 1.96 * sa,
  z = ea / sa, p = 2 * pnorm(-abs(ea / sa)))
cat("accuracy model converged:", ma$fit$convergence, "pdHess:", isTRUE(ma$sdr$pdHess), "\n")

res <- rbindlist(out, fill = TRUE)
res[, model := "log RT: us(0+stage|animal); accuracy: (1|animal)+diag(0+stage|animal)"]
write_out(res, "marmoset_effect_sizes.csv")
print(res[, .(quantity, estimate = round(estimate, 4), se = round(se, 4),
              ci = paste0("[", round(ci_lo, 3), ", ", round(ci_hi, 3), "]"),
              z = round(z, 2), p = signif(p, 3))])

## by-animal stage correlation matrix under us()
C <- glmmTMB::VarCorr(m)$cond$animal
sdv <- sqrt(diag(C)); R <- C / outer(sdv, sdv)
cm <- as.data.table(as.data.frame(round(R, 3)), keep.rownames = "stage")
write_out(cm, "marmoset_animal_stage_corr.csv")
cat("\nby-animal stage correlations (log RT), us(0+stage|animal):\n"); print(cm)
cat("\nmean off-diagonal correlation:",
    round(mean(R[upper.tri(R)]), 3), "\n")
cat("\nDONE effect sizes\n")
