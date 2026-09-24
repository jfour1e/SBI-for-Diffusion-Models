## Animal-level permutation test for the marmoset group x stage effects: permutes
## animal->group labels and refits the RT LMM and accuracy GLMM each time.
## Statistics: Wald chi2(5) for group:stage, per-stage Shank3 - WT t/z, max |t|.
##
## Usage (cluster):  qsub -V submit_behaviour_perm.sh
##        (locally)  NPERM=50 NCORE=4 Rscript scripts/behaviour_mixed_perm.R

source("scripts/behaviour_mixed_common.R")
suppressPackageStartupMessages(library(parallel))

NPERM <- as.integer(Sys.getenv("NPERM", "1000"))
NCORE <- as.integer(Sys.getenv("NCORE", "16"))
SEED  <- as.integer(Sys.getenv("SEED", "20260819"))
STAGES <- c("100-0", "90-10", "80-20", "70-30", "60-40", "randomProb")

d <- fread(file.path(OUT, "trials_marmoset.csv.gz"))
d[, `:=`(stage = factor(stage, levels = STAGES), animal = factor(animal),
         session = factor(session), engaged = factor(engaged, levels = c("FALSE","TRUE")))]
amap <- unique(d[, .(animal, group)])
amap <- amap[match(levels(d$animal), as.character(animal))]
stopifnot(!anyNA(amap$group), nrow(amap) == nlevels(d$animal))
## group is assigned by integer indexing on the animal factor (amap is aligned to its levels).
set_group <- function(dd, labels)
  dd[, group := factor(labels[as.integer(animal)], levels = c("WT", "Shank3"))]
cat(sprintf("n=%d trials, %d animals (%s), NPERM=%d NCORE=%d\n", nrow(d), nrow(amap),
            paste(capture.output(print(table(amap$group))), collapse = " "), NPERM, NCORE))

LC <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

## ---- statistics ----
## Per-stage contrast = b[groupShank3] + b[groupShank3:stage_s], i.e. L %*% b.
contrast_L <- function(nms) {
  L <- matrix(0, nrow = length(STAGES), ncol = length(nms),
              dimnames = list(STAGES, nms))
  L[, "groupShank3"] <- 1
  for (s in STAGES[-1]) {
    k <- paste0("groupShank3:stage", s)
    if (k %in% nms) L[s, k] <- 1
  }
  L
}

stats_from <- function(b, V, which_int) {
  L <- contrast_L(names(b))
  est <- as.vector(L %*% b)
  se  <- sqrt(diag(L %*% V %*% t(L)))
  bi  <- b[which_int]; Vi <- V[which_int, which_int, drop = FALSE]
  chi <- as.numeric(t(bi) %*% solve(Vi) %*% bi)
  list(chi = chi, t = est / se, est = est, se = se,
       maxabst = max(abs(est / se)))
}

fit_stats <- function(dd) {
  r <- lmer(log_rt ~ group * stage + engaged + (1 | animal) + (1 | animal:session),
            dd, REML = TRUE, control = LC)
  br <- lme4::fixef(r); Vr <- as.matrix(vcov(r))
  ir <- grep("^groupShank3:stage", names(br))
  sr <- stats_from(br, Vr, ir)

  a <- glmmTMB(correct ~ group * stage + engaged + (1 | animal) + (1 | animal:session),
               dd, binomial)
  ba <- glmmTMB::fixef(a)$cond; Va <- as.matrix(vcov(a)$cond)
  ia <- grep("^groupShank3:stage", names(ba))
  sa <- stats_from(ba, Va, ia)
  list(rt = sr, acc = sa)
}

## ---- observed ----
cat("fitting observed...\n")
t0 <- Sys.time()
set_group(d, amap$group)
obs <- fit_stats(d)
cat(sprintf("observed fit: %.1fs\n", as.numeric(difftime(Sys.time(), t0, units = "secs"))))
cat("obs RT  chi2(5) =", round(obs$rt$chi, 3), " max|t| =", round(obs$rt$maxabst, 3), "\n")
cat("obs ACC chi2(5) =", round(obs$acc$chi, 3), " max|z| =", round(obs$acc$maxabst, 3), "\n")

## ---- permutations ----
set.seed(SEED)
perms <- lapply(seq_len(NPERM), function(i) sample(amap$group))

one <- function(i) {
  dd <- copy(d)
  set_group(dd, perms[[i]])
  out <- try(fit_stats(dd), silent = TRUE)
  if (inherits(out, "try-error")) return(NULL)
  data.table(perm = i,
             rt_chi = out$rt$chi, rt_maxabst = out$rt$maxabst,
             acc_chi = out$acc$chi, acc_maxabsz = out$acc$maxabst,
             rt_t = list(out$rt$t), acc_z = list(out$acc$t))
}

cat("running", NPERM, "permutations on", NCORE, "cores...\n")
t0 <- Sys.time()
res <- mclapply(seq_len(NPERM), one, mc.cores = NCORE, mc.preschedule = FALSE)
cat(sprintf("permutations: %.1f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
res <- rbindlist(Filter(Negate(is.null), res))
cat("successful permutations:", nrow(res), "of", NPERM, "\n")

RT_T  <- do.call(rbind, res$rt_t);  colnames(RT_T)  <- STAGES
ACC_Z <- do.call(rbind, res$acc_z); colnames(ACC_Z) <- STAGES
B <- nrow(res)
pv <- function(nulls, obsv) (1 + sum(nulls >= obsv)) / (1 + length(nulls))

omni <- data.table(
  statistic = c("RT: group x stage Wald chi2(5)", "ACC: group x stage Wald chi2(5)"),
  observed  = c(obs$rt$chi, obs$acc$chi),
  p_perm    = c(pv(res$rt_chi, obs$rt$chi), pv(res$acc_chi, obs$acc$chi)),
  p_asymptotic = c(pchisq(obs$rt$chi, 5, lower.tail = FALSE),
                   pchisq(obs$acc$chi, 5, lower.tail = FALSE)),
  n_perm = B)

per_stage <- rbindlist(lapply(seq_along(STAGES), function(k) rbindlist(list(
  data.table(outcome = "log RT", stage = STAGES[k],
             estimate = obs$rt$est[k], se = obs$rt$se[k], t = obs$rt$t[k],
             p_perm_uncorrected = pv(abs(RT_T[, k]), abs(obs$rt$t[k])),
             p_perm_maxT_corrected = pv(res$rt_maxabst, abs(obs$rt$t[k]))),
  data.table(outcome = "accuracy (logit)", stage = STAGES[k],
             estimate = obs$acc$est[k], se = obs$acc$se[k], t = obs$acc$t[k],
             p_perm_uncorrected = pv(abs(ACC_Z[, k]), abs(obs$acc$t[k])),
             p_perm_maxT_corrected = pv(res$acc_maxabsz, abs(obs$acc$t[k])))))))
per_stage[, n_perm := B]

write_out(omni, "marmoset_perm_omnibus.csv")
write_out(per_stage, "marmoset_perm_per_stage.csv")
nd <- cbind(as.data.table(RT_T), as.data.table(ACC_Z))
setnames(nd, c(paste0("rt_", STAGES), paste0("acc_", STAGES)))
fwrite(nd, file.path(OUT, "marmoset_perm_null_draws.csv.gz"))
cat("\nDONE perm\n")
