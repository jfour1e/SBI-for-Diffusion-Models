## Shared helpers for the behavioural mixed-model analysis.

suppressPackageStartupMessages({
  library(data.table); library(lme4); library(lmerTest)
  library(glmmTMB);   library(emmeans); library(clubSandwich)
})

OUT <- Sys.getenv("OUTDIR", "hierarchical/behaviour_mixed_models")
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

## ---- fixed-effect tables ---------------------------------------------------

## LMM fitted with lmerTest: Satterthwaite ddf + t-based CI.
tidy_lmerTest <- function(m, model) {
  co <- summary(m)$coefficients
  df <- co[, "df"]
  crit <- qt(0.975, df)
  data.table(model = model, term = rownames(co),
             estimate = co[, "Estimate"], se = co[, "Std. Error"],
             ci_lo = co[, "Estimate"] - crit * co[, "Std. Error"],
             ci_hi = co[, "Estimate"] + crit * co[, "Std. Error"],
             statistic = co[, "t value"], df = df,
             p = co[, "Pr(>|t|)"], method = "LMM (REML), Satterthwaite ddf")
}

## GLMM / glmmTMB: Wald z + normal CI.
tidy_glmmTMB <- function(m, model, comp = "cond", method = "GLMM (Laplace), Wald z") {
  co <- summary(m)$coefficients[[comp]]
  if (is.null(co) || !nrow(co)) return(NULL)
  data.table(model = model, term = rownames(co),
             estimate = co[, 1], se = co[, 2],
             ci_lo = co[, 1] - 1.96 * co[, 2],
             ci_hi = co[, 1] + 1.96 * co[, 2],
             statistic = co[, 3], df = NA_real_, p = co[, 4], method = method)
}

## ---- likelihood-ratio tests ------------------------------------------------

lrt <- function(reduced, full, label) {
  a <- anova(reduced, full)
  k <- nrow(a)
  ## use `Chi Df` (df difference) when present, else `Df`
  ddf <- if ("Chi Df" %in% names(a)) a[["Chi Df"]][k] else a$Df[k]
  data.table(test = label,
             df = ddf, chisq = a$Chisq[k], p = a$`Pr(>Chisq)`[k],
             AIC_reduced = a$AIC[1], AIC_full = a$AIC[k],
             BIC_reduced = a$BIC[1], BIC_full = a$BIC[k],
             method = "likelihood-ratio test (ML refit where needed)")
}

## ---- variance components ---------------------------------------------------

vc_table <- function(m, model) {
  if (inherits(m, "glmmTMB")) {
    vc <- glmmTMB::VarCorr(m)$cond
    rows <- rbindlist(lapply(names(vc), function(g) {
      V <- vc[[g]]
      data.table(grp = g, var1 = colnames(V), var2 = NA_character_,
                 vcov = diag(V), sdcor = sqrt(diag(V)))
    }), fill = TRUE)
    sc <- attr(vc, "sc")
    if (!is.null(sc) && is.finite(sc))
      rows <- rbind(rows, data.table(grp = "Residual", var1 = NA_character_,
                                     var2 = NA_character_, vcov = sc^2, sdcor = sc))
    rows[, model := model]
    return(rows[])
  }
  vc <- as.data.table(as.data.frame(lme4::VarCorr(m)))
  vc[, `:=`(model = model)]
  vc[]
}

## glmmTMB random-effect SDs with SEs on the log scale, from the TMB sdreport.
glmmTMB_logsd <- function(m, model) {
  sdr <- TMB::sdreport(m$obj, getJointPrecision = FALSE)
  pars <- summary(sdr, "fixed")
  idx <- grep("^theta$", rownames(pars))
  if (!length(idx)) return(NULL)
  vcn <- glmmTMB::VarCorr(m)$cond
  nms <- unlist(lapply(names(vcn), function(g) paste0(g, ": ", colnames(vcn[[g]]))))
  n <- min(length(idx), length(nms))
  data.table(model = model, term = nms[seq_len(n)],
             log_sd = pars[idx[seq_len(n)], 1], se = pars[idx[seq_len(n)], 2])
}

write_out <- function(dt, file) {
  fwrite(dt, file.path(OUT, file))
  cat("wrote", file.path(OUT, file), "-", nrow(dt), "rows\n")
}
