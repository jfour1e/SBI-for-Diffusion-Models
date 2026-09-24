## Group SD ratios from the *_dispersion_logsd.csv written by behaviour_mixed_{marmoset,human}.R.
##
## Usage: Rscript scripts/behaviour_mixed_ratios.R

source("scripts/behaviour_mixed_common.R")

## "animal:session: groupWT" -> component "animal:session", group "WT".
split_term <- function(term) {
  comp <- sub(":\\s*group[^:]*$", "", term)
  grp  <- sub("^.*:\\s*group", "", term)
  list(component = comp, group = grp)
}

ratios_for <- function(species, ref) {
  f <- file.path(OUT, sprintf("%s_dispersion_logsd.csv", species))
  if (!file.exists(f)) return(NULL)
  t <- fread(f)
  out <- list()

  re <- t[!is.na(log_sd)]
  if (nrow(re)) {
    sp <- split_term(re$term)
    re[, `:=`(component = sp$component, grp = sp$group)]
    for (mdl in unique(re$model)) for (cmp in unique(re[model == mdl, component])) {
      z <- re[model == mdl & component == cmp]
      r0 <- z[grp == ref]
      if (!nrow(r0)) next
      for (g in setdiff(z$grp, ref)) {
        r1 <- z[grp == g]
        dl <- r1$log_sd - r0$log_sd
        se <- sqrt(r1$se^2 + r0$se^2)
        out[[length(out) + 1]] <- data.table(
          species = species, model = mdl, component = cmp,
          group = g, reference = ref,
          sd_reference = exp(r0$log_sd), sd_group = exp(r1$log_sd),
          ratio = exp(dl), ratio_lo95 = exp(dl - 1.96 * se), ratio_hi95 = exp(dl + 1.96 * se),
          log_ratio = dl, log_ratio_se = se, p_wald = 2 * pnorm(-abs(dl / se)),
          se_method = "difference of two log-SDs, SE via independent-blocks approximation")
      }
    }
  }

  ds <- t[is.na(log_sd) & grepl("^group", term)]
  for (i in seq_len(nrow(ds))) {
    e <- ds$estimate[i]; s <- ds$se[i]
    out[[length(out) + 1]] <- data.table(
      species = species, model = ds$model[i], component = "residual (within-unit)",
      group = sub("^group", "", ds$term[i]), reference = ref,
      sd_reference = NA_real_, sd_group = NA_real_,
      ratio = exp(e), ratio_lo95 = exp(e - 1.96 * s), ratio_hi95 = exp(e + 1.96 * s),
      log_ratio = e, log_ratio_se = s, p_wald = ds$p[i],
      se_method = "dispformula coefficient (exact SE)")
  }
  rbindlist(out, fill = TRUE)
}

res <- rbindlist(list(ratios_for("marmoset", "WT"), ratios_for("human", "TD")), fill = TRUE)
write_out(res, "dispersion_ratios.csv")
print(res[, .(species, component, group, ratio = round(ratio, 3),
              lo = round(ratio_lo95, 3), hi = round(ratio_hi95, 3),
              p = signif(p_wald, 3))])
