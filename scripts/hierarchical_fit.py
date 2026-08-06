#!/usr/bin/env python
"""Stage 2 driver: fit the hierarchical model and write the contrasts.

Two species paths, one script:

* **two-level** (humans) — one session per subject, so the stage-1 unit IS the subject.
* **three-level** (marmosets, and mice later) — sessions nest inside animals nest inside
  groups, with stage as a fixed effect and engagement as a session-level covariate.

Which one runs is decided by `spec.has_subject_level`, never by a flag, so a species cannot
be fitted with the wrong structure by mistake.

Outputs (in OUTDIR)
-------------------
  trace.nc                    full posterior (arviz netcdf)
  stage1_units.csv            per-unit stage-1 summaries, lam, PD status
  group_mean_contrasts.csv    non-reference minus reference, per parameter
  variability_contrasts.csv   log sigma ratios, per parameter (level=between[,within])
  group_means_natural.csv     group-level typical values in natural units
  shrinkage_estimates.csv     raw vs partial-pooled per-unit estimates
  diagnostics.csv             R-hat / ESS per population parameter
  contrast_draws.npz          raw contrast draws, for cross-species alignment (Task 6)
  unit_downweighting.csv      per-unit Student-t weight u (outlier diagnostic)
  manifest.json               everything needed to reproduce, plus diagnostics summary

three-level only:
  per_stage_contrasts.csv     Delta + beta_gxs[group, stage]
  covariate_effects.csv       beta_eng, per parameter
  animal_estimates.csv        shrinkage-corrected per-animal estimates
  design_counts.csv           sessions per (group, stage) — the design, made visible

Usage
-----
    SPECIES=human OUTDIR=hierarchical/human python scripts/hierarchical_fit.py
    SPECIES=marmoset SOURCE_DIR=group_outputs_sessions OUTDIR=hierarchical/marmoset \
        python scripts/hierarchical_fit.py
    DROP_PARAMS=p_lapse OUTDIR=hierarchical/marmoset_6d python scripts/hierarchical_fit.py
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

SPECIES = os.environ.get("SPECIES", "human")
OUTDIR = os.environ.get("OUTDIR", f"hierarchical/{SPECIES}")
_DEFAULT_SOURCE = {"human": "group_outputs_humans", "marmoset": "group_outputs_sessions"}
SOURCE_DIR = os.environ.get("SOURCE_DIR", _DEFAULT_SOURCE.get(SPECIES, ""))
DIVIDE_MODE = os.environ.get("DIVIDE_MODE", "adaptive")
ROBUST = os.environ.get("ROBUST", "1") not in ("0", "false", "False")
CORR = os.environ.get("CORR", "lkj")
POP_DIST = os.environ.get("POP_DIST", "student_t")
ANIMAL_DIST = os.environ.get("ANIMAL_DIST", "normal")
EPS_FRAC_ENV = os.environ.get("EPS_FRAC")
MIN_TRIALS = int(os.environ.get("MIN_TRIALS", "0"))
# Sensitivity arm: drop weakly identified dimensions before the prior division.
DROP_PARAMS = tuple(p for p in os.environ.get("DROP_PARAMS", "").split(",") if p)
NUM_WARMUP = int(os.environ.get("NUM_WARMUP", "1000"))
NUM_SAMPLES = int(os.environ.get("NUM_SAMPLES", "1000"))
NUM_CHAINS = int(os.environ.get("NUM_CHAINS", "4"))
SEED = int(os.environ.get("SEED", "0"))
KAPPA = float(os.environ.get("KAPPA", "3.0"))
# Historical name TAU_LOG_SD kept as a fallback so old submit scripts still work.
SIGMA_LOG_SD = float(os.environ.get("SIGMA_LOG_SD", os.environ.get("TAU_LOG_SD", "0.5")))
TARGET_ACCEPT = float(os.environ.get("TARGET_ACCEPT", "0.8"))
# --- CPU parallelism -------------------------------------------------------------------
# `nproc` reports 1 here only because OMP_NUM_THREADS=1; the real allocation is NSLOTS (SGE)
# and CPU affinity is wider. JAX exposes one host device by default, so num_chains>1 with
# chain_method="sequential" serialises the chains onto a single core AND recompiles per
# chain. Forcing one host device per chain and using chain_method="parallel" measured 47.1s
# -> 2.1s on the human two-level model (4 chains x 400 iters). Must be set BEFORE jax is
# imported, hence at module scope.
CHAIN_METHOD = os.environ.get("CHAIN_METHOD", "parallel")
_slots = int(os.environ.get("NSLOTS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
HOST_DEVICES = int(os.environ.get("HOST_DEVICES", max(1, min(_slots, NUM_CHAINS))))
if CHAIN_METHOD == "parallel" and HOST_DEVICES > 1:
    _xla = os.environ.get("XLA_FLAGS", "")
    if "xla_force_host_platform_device_count" not in _xla:
        os.environ["XLA_FLAGS"] = (
            f"{_xla} --xla_force_host_platform_device_count={HOST_DEVICES}").strip()

# Diagnostic gates. A fit that violates these is reported as FAILED, not quietly used.
# Live NUTS progress. Off by default (it is noisy in batch logs), but for multi-hour runs
# there is otherwise NO way to tell progress from a hung job — the only signals are CPU time
# and memory. Set PROGRESS=1 for a calibration run to measure iterations/sec on a given node.
PROGRESS = os.environ.get("PROGRESS", "0") in ("1", "true", "True")
MAX_RHAT = float(os.environ.get("MAX_RHAT", "1.01"))
MIN_ESS = float(os.environ.get("MIN_ESS", "400"))

# Hard cohort gate, same contract as scripts/fit_all_humans.py. `"ASD=71,TD=33,PMS=7"` for
# the corrected human cohort; empty disables the check and records checked=false.
# Stage 2 must not be able to inherit a wrong cohort from stage 1 without saying so.
EXPECT_GROUPS_RAW = os.environ.get("EXPECT_GROUPS", "")


def _source_provenance(source_dir: str) -> list[dict]:
    """Provenance for the stage-1 artifacts this fit consumes.

    Records the stage-1 manifest and unit table by content hash, and — transitively — the
    trials file stage 1 itself read, so a stage-2 result can always be traced back to raw
    data. This is the gap that made the 206-subject human fit unauditable.
    """
    from sbi_for_diffusion_models.provenance import file_provenance

    recs = []
    for fname, role in (("manifest.json", "stage1_manifest"),
                        ("all_subjects.csv", "stage1_units"),
                        ("all_sessions.csv", "stage1_units")):
        p = os.path.join(source_dir, fname)
        if os.path.exists(p):
            recs.append(file_provenance(p, role=role))
    # Transitively pull the raw trials file recorded by stage 1.
    mpath = os.path.join(source_dir, "manifest.json")
    if os.path.exists(mpath):
        with open(mpath) as f:
            m = json.load(f)
        for rec in m.get("inputs", []):
            recs.append({**rec, "role": f"stage1::{rec.get('role', 'input')}"})
        if not m.get("inputs") and m.get("data_path"):
            recs.append({"role": "stage1::trials_csv (path only, no hash recorded)",
                         "path_given": m["data_path"]})
    return recs


def _diagnostics(idata, var_names, outdir):
    import arviz as az

    summ = az.summary(idata, var_names=var_names, round_to=None)
    summ.to_csv(os.path.join(outdir, "diagnostics.csv"))
    max_rhat = float(summ["r_hat"].max())
    min_ess = float(summ[["ess_bulk", "ess_tail"]].min().min())
    n_div = int(np.sum(idata.sample_stats["diverging"].values)) \
        if "diverging" in idata.sample_stats else -1
    ok = (max_rhat <= MAX_RHAT) and (min_ess >= MIN_ESS) and (n_div == 0)
    print(f"  diagnostics: max R-hat={max_rhat:.4f} (<= {MAX_RHAT}), "
          f"min ESS={min_ess:.0f} (>= {MIN_ESS}), divergences={n_div}  "
          f"-> {'PASS' if ok else 'FAIL'}")
    if n_div > 0:
        print("  NOTE: divergences in this model usually mean the non-centred "
              "parameterisation is not being used. Fix the parameterisation rather than "
              "raising target_accept.")
    worst = summ.sort_values("r_hat", ascending=False).head(3)
    print(f"  worst R-hat rows:\n{worst[['r_hat', 'ess_bulk']].to_string()}")
    return dict(max_rhat=max_rhat, min_ess=min_ess, n_divergences=n_div,
                max_rhat_threshold=MAX_RHAT, min_ess_threshold=MIN_ESS,
                passed=bool(ok)), ok


def _downweighting(post, outdir, unit_names, group_of_unit, label="unit"):
    """Report and save the Student-t mixing weights.

    Never report a variability contrast without this — Task 3 showed a Normal population
    fabricates variability findings, and `u` is the evidence that the robust model is
    actually catching the offenders rather than merely being robust in principle.
    """
    nu_d = np.asarray(post["nu"])
    u_d = np.asarray(post["u"]).mean(axis=0)
    print(f"  population df nu: median={np.median(nu_d):.2f} "
          f"[{np.percentile(nu_d, 2.5):.2f}, {np.percentile(nu_d, 97.5):.2f}] "
          f"(low = heavy tails = outliers being down-weighted)")
    print(f"  u (per-{label} down-weighting): median={np.median(u_d):.3f}, "
          f"p90={np.percentile(u_d, 90):.2f}, max={u_d.max():.1f}, "
          f"{int((u_d > 3).sum())} units with u>3, {int((u_d > 10).sum())} with u>10")
    order = np.argsort(-u_d)[:8]
    print(f"  most down-weighted {label}s (posterior mean u, higher = more discounted):")
    for j in order:
        print(f"    {unit_names[j]:44s} group={group_of_unit[j]:7s} u={u_d[j]:8.2f}")
    df = pd.DataFrame(dict(unit=unit_names, group=group_of_unit, u_mean=u_d))
    df.sort_values("u_mean", ascending=False).to_csv(
        os.path.join(outdir, "unit_downweighting.csv"), index=False)
    return dict(
        nu_median=float(np.median(nu_d)),
        nu_lo95=float(np.percentile(nu_d, 2.5)),
        nu_hi95=float(np.percentile(nu_d, 97.5)),
        u_median=float(np.median(u_d)), u_p90=float(np.percentile(u_d, 90)),
        u_max=float(u_d.max()), n_u_gt3=int((u_d > 3).sum()),
        n_u_gt10=int((u_d > 10).sum()),
    )


def _show(df, cols):
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


# ------------------------------------------------------------------------------ two level


def fit_two_level(spec, prior, H, jax, MCMC, NUTS, az):
    eps_kw = {"eps_frac": float(EPS_FRAC_ENV)} if EPS_FRAC_ENV else {}
    t0 = time.time()
    units = H.load_human_units(SOURCE_DIR, spec, mode=DIVIDE_MODE, robust=ROBUST,
                               drop_params=DROP_PARAMS, **eps_kw)
    counts = H.group_counts(units)
    div = H.divide_summary(units)
    print(f"  loaded {len(units)} units in {time.time() - t0:.1f}s  groups={counts}")
    print(f"  prior division: full-PD {div['frac_pd_full']:.1%}, "
          f"lam median {div['lam_median']:.3f}, {div['n_lam_below_1']} units with lam<1")

    H.stage1_table(units, prior).to_csv(os.path.join(OUTDIR, "stage1_units.csv"),
                                        index=False)
    m_obs, S_obs, group_idx, labels = H.units_to_arrays(units, spec)
    unit_names = [u.unit for u in units]

    hyper = H.model_hyperparams(kappa=KAPPA, sigma_log_sd=SIGMA_LOG_SD, corr=CORR,
                                pop_dist=POP_DIST)
    model_args = (m_obs, S_obs, group_idx, len(labels), prior.loc_arr, prior.scale_arr)
    model_kwargs = dict(kappa=KAPPA, sigma_log_sd=SIGMA_LOG_SD, corr=CORR,
                        pop_dist=POP_DIST)

    print(f"  NUTS: {NUM_CHAINS} chains x ({NUM_WARMUP} warmup + {NUM_SAMPLES} samples)")
    t0 = time.time()
    mcmc = MCMC(
        NUTS(H.two_level_model, target_accept_prob=TARGET_ACCEPT),
        num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES, num_chains=NUM_CHAINS,
        chain_method=CHAIN_METHOD, progress_bar=PROGRESS,
    )
    mcmc.run(jax.random.PRNGKey(SEED), *model_args, **model_kwargs)
    fit_s = time.time() - t0
    print(f"  sampled in {fit_s:.1f}s")

    idata = az.from_numpyro(mcmc)
    idata.to_netcdf(os.path.join(OUTDIR, "trace.nc"))
    var_names = ["mu_group", "log_sigma_between"] + (
        ["nu"] if POP_DIST == "student_t" else [])
    diag, ok = _diagnostics(idata, var_names, OUTDIR)

    post = mcmc.get_samples()
    extra = {}
    if POP_DIST == "student_t":
        extra["downweighting"] = _downweighting(
            post, OUTDIR, unit_names, [labels[g] for g in group_idx], "subject")
    mu_group = np.asarray(post["mu_group"])
    # Under a Student-t population, `sigma_between` is the t SCALE; `sigma_between_sd` is
    # the implied actual SD (larger by sqrt(nu/(nu-2))). Report the SD, since that is what
    # "between-unit variability" means to a reader. Between-group CONTRASTS are identical
    # either way, because nu is shared and the factor cancels.
    sigma_b = np.asarray(post.get("sigma_between_sd", post["sigma_between"]))
    sigma_b_scale = np.asarray(post["sigma_between"])
    L_corr = np.asarray(post["L_corr"]) if "L_corr" in post else None

    ref = spec.reference_group
    gmc = H.group_mean_contrasts(mu_group, labels, ref, prior, sigma_between=sigma_b)
    gmc.to_csv(os.path.join(OUTDIR, "group_mean_contrasts.csv"), index=False)
    vc = H.variability_contrasts(sigma_b, labels, ref, prior, level="between")
    vc.to_csv(os.path.join(OUTDIR, "variability_contrasts.csv"), index=False)
    H.group_means_natural(mu_group, labels, prior).to_csv(
        os.path.join(OUTDIR, "group_means_natural.csv"), index=False)
    H.shrinkage_estimates(
        m_obs, S_obs, group_idx, mu_group, sigma_b_scale, L_corr, prior,
        unit_names=unit_names, seed=SEED,
    ).to_csv(os.path.join(OUTDIR, "shrinkage_estimates.csv"), index=False)

    ref_i = labels.index(ref)
    deltas = {g: mu_group[:, labels.index(g), :] - mu_group[:, ref_i, :]
              for g in labels if g != ref}
    np.savez(os.path.join(OUTDIR, "contrast_draws.npz"),
             param_names=np.array(prior.param_names), reference=ref, **deltas)

    print(f"\n=== group mean contrasts (positive = group > {ref}) ===")
    _show(gmc, ["group", "param", "median", "lo95", "hi95", "p_direction",
                "excludes_zero", "std_median"])
    print(f"\n=== between-subject variability contrasts (log sigma ratio vs {ref}) ===")
    _show(vc, ["group", "param", "level", "median", "lo95", "hi95", "fold_change",
               "p_direction", "excludes_zero"])

    return dict(n_units=len(units), group_counts=counts, group_labels=labels,
                stage1_division=div, hyperparams=hyper, fit_seconds=round(fit_s, 1),
                diagnostics=diag, **extra), ok


# ---------------------------------------------------------------------------- three level


def fit_three_level(spec, prior, H, jax, MCMC, NUTS, az):
    eps_kw = {"eps_frac": float(EPS_FRAC_ENV)} if EPS_FRAC_ENV else {}
    t0 = time.time()
    units = H.load_marmoset_session_units(
        SOURCE_DIR, spec, mode=DIVIDE_MODE, robust=ROBUST, min_trials=MIN_TRIALS,
        drop_params=DROP_PARAMS, **eps_kw)
    counts = H.group_counts(units)
    div = H.divide_summary(units)
    print(f"  loaded {len(units)} sessions in {time.time() - t0:.1f}s  "
          f"sessions per group={counts}")
    print(f"  prior division: full-PD {div['frac_pd_full']:.1%}, "
          f"lam median {div['lam_median']:.3f}, p10 {div['lam_p10']:.3f}, "
          f"min {div['lam_min']:.3f}, {div['n_lam_below_1']} sessions with lam<1")

    H.stage1_table(units, prior).to_csv(os.path.join(OUTDIR, "stage1_units.csv"),
                                        index=False)
    design = H.units_to_design(units, spec)      # runs its own indexing self-check
    labels = design.group_labels
    ref = spec.reference_group
    ref_i = design.reference_index(ref)

    cc = design.cell_counts()
    print(f"  design: {design.n_sessions} sessions, {design.n_animals} animals "
          f"({dict(cc.groupby('group').animal.nunique())}), "
          f"{design.n_stages} stages {design.stage_labels}")
    print("  sessions per group x stage:\n"
          + cc.groupby(["group", "stage"]).size().unstack(fill_value=0).to_string())
    cc.groupby(["group", "stage"]).size().rename("n_sessions").reset_index().to_csv(
        os.path.join(OUTDIR, "design_counts.csv"), index=False)
    if design.X is not None:
        print(f"  covariates {design.covariate_names}: "
              f"mean {np.round(design.X.mean(axis=0), 3).tolist()}")

    hyper = H.model_hyperparams(kappa=KAPPA, sigma_log_sd=SIGMA_LOG_SD, corr=CORR,
                                pop_dist=POP_DIST, animal_dist=ANIMAL_DIST,
                                beta_scale_frac=0.5)
    model_args = (design.m_obs, design.S_obs, design.animal_idx, design.animal_group_idx,
                  design.stage_idx, design.X, design.n_groups, design.n_animals,
                  design.n_stages, prior.loc_arr, prior.scale_arr)
    model_kwargs = dict(reference_group=ref_i, kappa=KAPPA, sigma_log_sd=SIGMA_LOG_SD,
                        corr=CORR, pop_dist=POP_DIST, animal_dist=ANIMAL_DIST)

    print(f"  NUTS: {NUM_CHAINS} chains x ({NUM_WARMUP} warmup + {NUM_SAMPLES} samples), "
          f"target_accept={TARGET_ACCEPT}")
    t0 = time.time()
    mcmc = MCMC(
        NUTS(H.three_level_model, target_accept_prob=TARGET_ACCEPT),
        num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES, num_chains=NUM_CHAINS,
        chain_method=CHAIN_METHOD, progress_bar=PROGRESS,
    )
    mcmc.run(jax.random.PRNGKey(SEED), *model_args, **model_kwargs)
    fit_s = time.time() - t0
    print(f"  sampled in {fit_s:.1f}s ({fit_s / 60:.1f} min)")

    idata = az.from_numpyro(mcmc)
    idata.to_netcdf(os.path.join(OUTDIR, "trace.nc"))
    var_names = ["mu_group", "log_sigma_between", "log_sigma_within", "beta_stage"]
    if design.X is not None:
        var_names.append("beta_cov")
    if design.n_groups > 1:
        var_names.append("beta_gxs_raw")
    if POP_DIST == "student_t":
        var_names.append("nu")
    diag, ok = _diagnostics(idata, var_names, OUTDIR)

    post = mcmc.get_samples()
    extra = {}
    if POP_DIST == "student_t":
        extra["downweighting"] = _downweighting(
            post, OUTDIR, design.unit_names,
            [labels[g] for g in design.session_group_idx], "session")

    mu_group = np.asarray(post["mu_group"])                       # (n, G, D)
    beta_gxs = np.asarray(post["beta_gxs"])                       # (n, G, S, D)
    beta_stage = np.asarray(post["beta_stage"])                   # (n, S, D)
    mu_animal = np.asarray(post["mu_animal"])                     # (n, A, D)
    sigma_between = np.asarray(post.get("sigma_between_sd", post["sigma_between"]))
    sigma_within = np.asarray(post.get("sigma_within_sd", post["sigma_within"]))

    # Identifiability constraints, verified on the DRAWS rather than trusted.
    con = dict(
        max_abs_beta_gxs_reference=float(np.abs(beta_gxs[:, ref_i]).max()),
        max_abs_beta_gxs_stage_sum=float(np.abs(beta_gxs.sum(axis=2)).max()),
        max_abs_beta_stage_sum=float(np.abs(beta_stage.sum(axis=1)).max()),
    )
    print(f"  identifiability: |beta_gxs[{ref}]|max="
          f"{con['max_abs_beta_gxs_reference']:.2e}, "
          f"|sum_s beta_gxs|max={con['max_abs_beta_gxs_stage_sum']:.2e}, "
          f"|sum_s beta_stage|max={con['max_abs_beta_stage_sum']:.2e}")
    for k, v in con.items():
        if v > 1e-4:
            raise SystemExit(f"identifiability constraint violated: {k} = {v:.3g}")

    gmc = H.group_mean_contrasts(mu_group, labels, ref, prior,
                                 sigma_between=sigma_between)
    gmc.to_csv(os.path.join(OUTDIR, "group_mean_contrasts.csv"), index=False)

    vc_b = H.variability_contrasts(sigma_between, labels, ref, prior, level="between")
    vc_w = H.variability_contrasts(sigma_within, labels, ref, prior, level="within")
    vc = pd.concat([vc_b, vc_w], ignore_index=True)
    vc.to_csv(os.path.join(OUTDIR, "variability_contrasts.csv"), index=False)

    psc = H.per_stage_contrasts(mu_group, beta_gxs, labels, design.stage_labels, ref, prior)
    psc.to_csv(os.path.join(OUTDIR, "per_stage_contrasts.csv"), index=False)

    ce, beta_cov = None, None
    if design.X is not None:
        beta_cov = np.asarray(post["beta_cov"])                   # (n, K, D)
        ce = H.covariate_effects(beta_cov, design.covariate_names, prior)
        ce.to_csv(os.path.join(OUTDIR, "covariate_effects.csv"), index=False)

    # `mu_group` is the group level at covariate = 0 (a DISENGAGED session, since engagement
    # is coded 0/1 and not centred). Natural-units reporting also gets the level at the
    # observed mean engagement, which is the more representative summary. Group CONTRASTS
    # are unaffected either way: beta_eng is shared across groups, so it cancels.
    H.group_means_natural(mu_group, labels, prior).to_csv(
        os.path.join(OUTDIR, "group_means_natural.csv"), index=False)
    if beta_cov is not None:
        shift = (design.X.mean(axis=0)[None, :, None] * beta_cov).sum(axis=1)  # (n, D)
        H.group_means_natural(mu_group + shift[:, None, :], labels, prior).to_csv(
            os.path.join(OUTDIR, "group_means_natural_at_mean_covariate.csv"), index=False)

    # Unpooled per-animal means, for the shrinkage figure.
    raw_animal = np.zeros((design.n_animals, prior.n_dims))
    for a in range(design.n_animals):
        raw_animal[a] = design.m_obs[design.animal_idx == a].mean(axis=0)
    H.animal_estimates(mu_animal, design.animal_labels, design.animal_group_idx,
                       labels, prior, raw=raw_animal).to_csv(
        os.path.join(OUTDIR, "animal_estimates.csv"), index=False)

    deltas = {g: mu_group[:, labels.index(g), :] - mu_group[:, ref_i, :]
              for g in labels if g != ref}
    per_stage = {
        f"stage__{g}__{s}": (mu_group[:, labels.index(g), :] - mu_group[:, ref_i, :]
                             + beta_gxs[:, labels.index(g), si, :])
        for g in labels if g != ref
        for si, s in enumerate(design.stage_labels)
    }
    np.savez(
        os.path.join(OUTDIR, "contrast_draws.npz"),
        param_names=np.array(prior.param_names), reference=ref,
        group_labels=np.array(labels), stage_labels=np.array(design.stage_labels),
        sigma_between=sigma_between, sigma_within=sigma_within,
        **deltas, **per_stage,
    )

    print(f"\n=== group mean contrasts, stage-averaged (positive = group > {ref}) ===")
    _show(gmc, ["group", "param", "median", "lo95", "hi95", "p_direction",
                "excludes_zero", "std_median"])
    print(f"\n=== variability contrasts (log sigma ratio vs {ref}) ===")
    _show(vc, ["group", "level", "param", "median", "lo95", "hi95", "fold_change",
               "p_direction", "excludes_zero"])
    if ce is not None:
        print("\n=== session-level covariate effects ===")
        _show(ce, ["covariate", "param", "median", "lo95", "hi95", "p_direction",
                   "excludes_zero"])
    print("\n=== per-stage group contrasts ===")
    _show(psc.sort_values(["param", "stage"]),
          ["group", "param", "stage", "median", "lo95", "hi95", "p_direction",
           "excludes_zero"])

    print("\n=== w_err CROSS-CHECK vs the frequentist engaged-only refit ===")
    print("    expected: Shank3 > WT at 80-20, 70-30, randomProb "
          "(Cohen's d 1.10 / 1.24 / 1.39)")
    w = psc[psc.param == "w_err"].set_index("stage")
    for s in design.stage_labels:
        if s in w.index:
            r = w.loc[s]
            print(f"    {s:11s} median={r['median']:+.4f}  "
                  f"[{r['lo95']:+.4f}, {r['hi95']:+.4f}]  "
                  f"P(>0)={r['p_positive']:.3f}  "
                  f"{'Shank3>WT' if r['median'] > 0 else 'Shank3<WT  <-- SIGN FLIP'}")

    animals_per_group = dict(cc.groupby("group").animal.nunique())
    return dict(
        n_units=design.n_sessions, n_animals=design.n_animals,
        group_counts=counts,
        animals_per_group={k: int(v) for k, v in animals_per_group.items()},
        group_labels=labels, stage_labels=design.stage_labels,
        covariate_names=design.covariate_names,
        stage1_division=div, hyperparams=hyper, fit_seconds=round(fit_s, 1),
        diagnostics=diag, identifiability=con, min_trials=MIN_TRIALS,
        omitted_sessions_note=(
            "Stage 1 fitted 2123 of 2130 sessions; the 7 omissions all had <=12 trials and "
            "none were engaged (posterior leakage, Task 4 Finding 5). They lean Shank3 "
            "(5 of 7, Fisher p=0.046) but are immaterial at this scale."
        ),
        **extra,
    ), ok


def main() -> None:
    import arviz as az
    import jax
    from numpyro.infer import MCMC, NUTS

    import sbi_for_diffusion_models.hierarchical as H

    spec = H.spec_for(SPECIES)
    os.makedirs(OUTDIR, exist_ok=True)
    prior = spec.prior()
    if DROP_PARAMS:
        prior = prior.subset(tuple(p for p in prior.param_names if p not in DROP_PARAMS))

    print(f"=== stage 2: {spec.name} "
          f"({'three-level' if spec.has_subject_level else 'two-level'}) ===")
    print(f"  model={spec.model_name}  prior: {prior.describe()}")
    print(f"  source={SOURCE_DIR}  outdir={OUTDIR}")
    print(f"  divide_mode={DIVIDE_MODE}  robust={ROBUST}  corr={CORR}  "
          f"pop_dist={POP_DIST}  eps_frac={EPS_FRAC_ENV or H.EPS_FRAC}"
          + (f"  DROPPED={list(DROP_PARAMS)}" if DROP_PARAMS else ""))

    from sbi_for_diffusion_models.provenance import assert_cohort, parse_expect_groups

    inputs = _source_provenance(SOURCE_DIR)
    print("  stage-1 inputs:")
    for rec in inputs:
        print(f"    {rec['role']:34s} {rec.get('path_resolved', rec.get('path_given'))}"
              + (f"  sha256={rec['sha256'][:16]}..." if rec.get("sha256") else ""))

    runner = fit_three_level if spec.has_subject_level else fit_two_level
    result, ok = runner(spec, prior, H, jax, MCMC, NUTS, az)

    # Hard cohort gate on the UNITS THAT WERE ACTUALLY FITTED. For humans the unit is the
    # subject, so this is directly the 71/33/7 check; for marmosets the unit is a session,
    # so an expectation here would be session counts (leave EXPECT_GROUPS empty).
    expected = parse_expect_groups(EXPECT_GROUPS_RAW)
    cohort = assert_cohort(result["group_counts"], expected, what=f"{spec.name} stage-2 cohort")
    print(f"\n  cohort: {cohort['counts']} (total {cohort['total']}) — "
          f"{'checked against ' + str(expected) if cohort['checked'] else 'NOT CHECKED (EXPECT_GROUPS unset)'}")

    manifest = dict(
        species=spec.name, model_name=spec.model_name, source_dir=SOURCE_DIR,
        inputs=inputs, cohort=cohort,
        reference_group=spec.reference_group,
        divide_mode=DIVIDE_MODE, robust=ROBUST, drop_params=list(DROP_PARAMS),
        eps_frac=float(EPS_FRAC_ENV) if EPS_FRAC_ENV else H.EPS_FRAC,
        num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES, num_chains=NUM_CHAINS,
        seed=SEED, target_accept=TARGET_ACCEPT,
        prior=dict(loc=list(prior.loc), scale=list(prior.scale),
                   kinds=list(prior.kinds), param_names=list(prior.param_names)),
        **result,
    )
    with open(os.path.join(OUTDIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nWrote stage-2 outputs to {OUTDIR}")
    if not ok:
        raise SystemExit(
            "MCMC diagnostics did not pass — do not report these contrasts until fixed."
        )


if __name__ == "__main__":
    main()
