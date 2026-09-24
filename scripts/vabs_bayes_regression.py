#!/usr/bin/env python
"""Sparse Bayesian regression of the Vineland-3 composite on the accumulator fit (horseshoe / lasso).

Models: intercept_only, accuracy, params, params_acc, params_acc_hist, params_acc_lasso,
me (measurement-error), params_acc_group. Outputs go to OUTDIR (default vabs_bayes/).

Usage: PYTHONPATH=src .venv/bin/python scripts/vabs_bayes_regression.py
Env:   MERGED_CSV, OUTDIR, DRAWS, TUNE, CHAINS, TARGET_ACCEPT, P0, SEED, FONT_SCALE
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MERGED = os.environ.get("MERGED_CSV", os.path.join(ROOT, "vabs_outputs/subjects_merged.csv"))
OUTDIR = os.environ.get("OUTDIR", os.path.join(ROOT, "vabs_bayes"))
DRAWS = int(os.environ.get("DRAWS", 2000))
TUNE = int(os.environ.get("TUNE", 2000))
CHAINS = int(os.environ.get("CHAINS", 4))
TARGET_ACCEPT = float(os.environ.get("TARGET_ACCEPT", 0.995))
P0 = float(os.environ.get("P0", 2))      # prior guess at the number of nonzero coefficients
SEED = int(os.environ.get("SEED", 0))
FS = float(os.environ.get("FONT_SCALE", 1.6))

# One host device per chain; XLA_FLAGS must be set before jax is imported.
CHAIN_METHOD = os.environ.get("CHAIN_METHOD", "parallel")
_slots = int(os.environ.get("NSLOTS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
HOST_DEVICES = int(os.environ.get("HOST_DEVICES", max(1, min(_slots, CHAINS))))
if CHAIN_METHOD == "parallel" and HOST_DEVICES > 1:
    _xla = os.environ.get("XLA_FLAGS", "")
    if "xla_force_host_platform_device_count" not in _xla:
        os.environ["XLA_FLAGS"] = (
            _xla + f" --xla_force_host_platform_device_count={HOST_DEVICES}").strip()

import arviz as az  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from model_param_figures import AXIS, INK, PARAM_LABEL, SURFACE  # noqa: E402
from prior_robustness_figures import SERIES  # noqa: E402

PARAMS = ["a0", "v", "B", "tau", "w_corr", "w_err"]
HIST = "p_rep_error"
SHORT = {"a0": "$a_0$", "v": "$v$", "B": "$B$", "tau": r"$\tau$", "w_corr": "$w_{corr}$",
         "w_err": "$w_{err}$", "accuracy": "accuracy", "p_rep_error": "P(rep | error)",
         "group[ASD]": "group: ASD", "group[PMS]": "group: PMS"}
ROPE = 0.05
SLAB_DF, SLAB_SCALE = 4.0, 2.0


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---- model ----
def regression(y, X=None, se=None, p=0, prior="horseshoe", n=0):
    """One linear model; `prior` selects the shrinkage family, `se` switches on measurement error."""
    a = numpyro.sample("intercept", dist.Normal(0.0, 1.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))

    if p == 0:
        numpyro.sample("y", dist.Normal(a, sigma), obs=y)
        return

    if prior == "normal" or p <= P0:
        # horseshoe tau0 is degenerate for p <= P0
        beta = numpyro.sample("beta", dist.Normal(jnp.zeros(p), 1.0))
    elif prior == "horseshoe":
        tau0 = (P0 / (p - P0)) / np.sqrt(n)
        tau = numpyro.sample("tau_raw", dist.HalfCauchy(1.0)) * tau0 * sigma
        lam = numpyro.sample("lam", dist.HalfCauchy(jnp.ones(p)))
        c2 = numpyro.sample("c2", dist.InverseGamma(SLAB_DF / 2, SLAB_DF / 2 * SLAB_SCALE ** 2))
        lam_t = jnp.sqrt(c2 * lam ** 2 / (c2 + tau ** 2 * lam ** 2))
        z = numpyro.sample("z", dist.Normal(jnp.zeros(p), 1.0))
        beta = numpyro.deterministic("beta", z * lam_t * tau)
    else:
        b = numpyro.sample("lasso_b", dist.HalfCauchy(1.0))
        beta = numpyro.sample("beta", dist.Laplace(jnp.zeros(p), b * sigma))

    if se is None:
        Xu = X
    else:
        s = numpyro.sample("x_scale", dist.HalfNormal(jnp.ones(p)))
        Xu = numpyro.sample("x_true", dist.Normal(jnp.zeros((n, p)), s))
        numpyro.sample("x_obs", dist.Normal(Xu, se), obs=X)

    numpyro.sample("y", dist.Normal(a + Xu @ beta, sigma), obs=y)


def fit(name: str, y, X, names, *, prior="horseshoe", se=None):
    n = len(y)
    p = 0 if X is None else X.shape[1]
    kw = dict(y=jnp.asarray(y), p=p, prior=prior, n=n)
    if p:
        kw["X"] = jnp.asarray(X)
    if se is not None:
        kw["se"] = jnp.asarray(se)
    mcmc = MCMC(NUTS(regression, target_accept_prob=TARGET_ACCEPT),
                num_warmup=TUNE, num_samples=DRAWS, num_chains=CHAINS,
                chain_method=CHAIN_METHOD, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(SEED), **kw)
        # log-likelihood of y only (not x_obs), built by hand below.
    idata = az.from_numpyro(mcmc, log_likelihood=False)
    post = mcmc.get_samples()
    aa = np.asarray(post["intercept"])
    ss = np.asarray(post["sigma"])
    if p:
        bb = np.asarray(post["beta"])
        Xf = np.asarray(post["x_true"]) if se is not None else np.asarray(X)
        mu = aa[:, None] + (np.einsum("dnp,dp->dn", Xf, bb) if se is not None else bb @ np.asarray(X).T)
    else:
        mu = np.repeat(aa[:, None], n, axis=1)
    ll = -0.5 * np.log(2 * np.pi * ss[:, None] ** 2) - 0.5 * ((y[None, :] - mu) / ss[:, None]) ** 2
    idata.add_groups({"log_likelihood": {"y": ll.reshape(CHAINS, DRAWS, n)}})
    idata.attrs["model_name"] = name
    idata.attrs["predictors"] = list(names)
    return idata, mu, ss


# ---- summaries ----
def bayes_r2(mu: np.ndarray, sig: np.ndarray) -> tuple[float, float, float]:
    """Bayesian R^2 per draw: var(fitted) / (var(fitted) + sigma^2)."""
    vf = mu.var(axis=1)
    r2 = vf / (vf + sig ** 2)
    return float(r2.mean()), float(np.quantile(r2, .025)), float(np.quantile(r2, .975))


def coef_table(idata, name: str) -> pd.DataFrame:
    if "beta" not in idata.posterior:
        return pd.DataFrame()
    b = idata.posterior["beta"].values.reshape(-1, idata.posterior["beta"].shape[-1])
    rows = []
    for j, nm in enumerate(idata.attrs["predictors"]):
        d = b[:, j]
        hdi = az.hdi(d, hdi_prob=0.95)
        rows.append({"model": name, "predictor": nm, "mean": d.mean(), "sd": d.std(),
                     "hdi_lo": float(hdi[0]), "hdi_hi": float(hdi[1]),
                     "p_direction": float(max((d > 0).mean(), (d < 0).mean())),
                     "p_abs_gt_rope": float((np.abs(d) > ROPE).mean())})
    return pd.DataFrame(rows)


def diag_row(name: str, idata) -> dict:
    v = [k for k in ("intercept", "sigma", "beta") if k in idata.posterior]
    s = az.summary(idata, var_names=v, round_to=8)
    st = idata.sample_stats
    return {"model": name, "max_rhat": float(s.r_hat.max()),
            "min_ess_bulk": float(s.ess_bulk.min()), "min_ess_tail": float(s.ess_tail.min()),
            "divergences": int(np.asarray(st["diverging"]).sum())}


# ---- figure ----
def make_figure(coefs: pd.DataFrame, comp: pd.DataFrame, out_base: str, fs: float):
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    has_asd = "ASD_only" in set(comp["sample"])
    ncol = 3 if has_asd else 2
    fig, axes = plt.subplots(1, ncol, figsize=((10.2 if has_asd else 7.6) * fs ** 0.55,
                                              3.4 * fs ** 0.55),
                             gridspec_kw={"width_ratios": [1.3] + [1.0] * (ncol - 1)},
                             layout="constrained")

    a = axes[0]
    ca = coefs[coefs["sample"] == "all"]
    show = ["accuracy", "p_rep_error", "v", "B", "a0", "tau", "w_corr", "w_err"]
    mods = [("params_acc_hist", "horseshoe", SERIES[0], "o"),
            ("params_acc_lasso", "lasso", SERIES[1], "^"),
            ("me", "horseshoe + meas. error", INK, "s")]
    for k, (mn, lab, col, mk) in enumerate(mods):
        d = ca[ca.model == mn].set_index("predictor")
        first = True
        for i, pr in enumerate(show):
            if pr not in d.index:
                continue
            r = d.loc[pr]
            yv = i + (k - 1) * 0.24
            sig = bool(r.hdi_lo > 0 or r.hdi_hi < 0)
            a.plot([r.hdi_lo, r.hdi_hi], [yv, yv], color=col, lw=1.5 * fs ** 0.7,
                   solid_capstyle="round", alpha=1.0 if sig else 0.45, zorder=3)
            a.plot([r["mean"]], [yv], marker=mk, ms=4.4 * fs ** 0.7, color=col,
                   mfc=col if sig else SURFACE, mec=col, mew=0.8 * fs ** 0.7, zorder=4,
                   linestyle="none", label=lab if first else None)
            first = False
    a.axvspan(-ROPE, ROPE, color="#eceae6", zorder=0, lw=0)
    a.axvline(0, color=INK, lw=0.6 * fs, ls=(0, (3, 3)), zorder=1)
    a.set_yticks(range(len(show)), [SHORT[x] for x in show], fontsize=7.0 * fs, color=INK)
    a.set_ylim(len(show) - 0.5, -0.5)
    a.set_xlabel("standardized coefficient  (95% HDI)", fontsize=7.2 * fs, color=INK)
    a.legend(fontsize=5.9 * fs, frameon=False, loc="lower right", handletextpad=0.4,
             labelspacing=0.3, borderpad=0.2)

    order = ["intercept_only", "accuracy", "params", "params_acc", "params_acc_hist",
             "params_acc_lasso", "me", "params_acc_group"]
    panels = [("all", "whole sample")] + ([("ASD_only", "ASD only")] if has_asd else [])
    for j, (sn, ttl) in enumerate(panels):
        b = axes[j + 1]
        cs = comp[comp["sample"] == sn]
        c = cs.set_index("model").reindex([o for o in order if o in set(cs.model)])
        ypos = np.arange(len(c))
        b.barh(ypos, c.loo_r2, color=SERIES[0], height=0.6, zorder=3)
        b.errorbar(c.loo_r2, ypos, xerr=c.loo_r2_se, fmt="none", ecolor=INK,
                   elinewidth=0.9 * fs ** 0.7, capsize=2.0 * fs ** 0.7, zorder=4)
        b.axvline(0, color=INK, lw=0.6 * fs, zorder=2)
        b.set_yticks(ypos, list(c.index), fontsize=6.2 * fs, color=INK)
        b.set_ylim(len(c) - 0.5, -0.5)
        b.set_xlabel("LOO predictive $R^2$", fontsize=7.2 * fs, color=INK)
        b.set_title(f"{ttl}  (n = {int(c.n.iloc[0])})", fontsize=7.5 * fs, color=INK, pad=3 * fs)

    for k, ax in enumerate(axes):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
            ax.spines[side].set_linewidth(0.6 * fs)
        ax.set_facecolor(SURFACE)
        ax.tick_params(labelsize=6.3 * fs, colors=INK, width=0.6 * fs, length=2.4)
        ax.text(-0.34 if k == 0 else -0.36, 1.10, "ABC"[k], transform=ax.transAxes,
                fontsize=10 * fs, fontweight="bold", color=INK, va="top", ha="left")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=600, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def caption(df, comp, coefs, rel, dg) -> str:
    n = len(df)
    L = [
        "Predicting adaptive function from the accumulator fit: sparse Bayesian regression.",
        "",
        f"n = {n} ("
        + ", ".join(f"{g} {int((df.group == g).sum())}" for g in ("TD", "ASD", "PMS"))
        + "). Outcome is the Vineland-3 Adaptive Behavior Composite, standardized. Predictors "
          "are the six free parameters of lapse_noleak_ar_human_v2, observed accuracy, and "
          "P(repeat | previous error), each standardized, so a coefficient is the change in "
          "composite SD per predictor SD.",
        "",
        "Panel A: posterior mean and 95% HDI per coefficient, under three priors. The shaded "
        f"band is the region of practical equivalence, |beta| < {ROPE}. Filled markers are "
        "coefficients whose HDI excludes zero. The regularized horseshoe (Piironen & Vehtari "
        f"2017, p0 = {P0:.0f} expected nonzero, slab df {SLAB_DF:.0f}, scale {SLAB_SCALE:.0f}) is "
        "primary; the Bayesian lasso is a prior-sensitivity check and shrinks less aggressively, "
        "so its intervals are wider away from zero; the measurement-error refit treats each "
        "predictor as a latent value observed with a known standard error.",
        "",
        "Panels B and C: leave-one-out predictive R^2 against that sample's intercept-only "
        "model. Panel C repeats the comparison inside the ASD group alone, where diagnostic "
        "group cannot act as a confound. This is the decision-relevant quantity -- whether the "
        "task predicts adaptive function in a subject the model has not seen.",
        "",
        "Measurement reliability of each predictor (1 - measurement variance / between-subject "
        "variance), from the stage-1 posterior SD, or a binomial SE for the two rate measures:",
    ]
    for _, r in rel.iterrows():
        L.append(f"  {r.predictor:12s} {r.reliability:.3f}")
    for sn, ttl in (("all", "WHOLE SAMPLE"), ("ASD_only", "ASD ONLY")):
        cc = comp[comp["sample"] == sn]
        if not len(cc):
            continue
        c = cc.set_index("model")
        L += ["", f"{ttl} (n = {int(cc.n.iloc[0])}). LOO R^2 is referenced to the "
                  "intercept-only model; its SE and every elpd difference use the PAIRED "
                  "pointwise SE, the correct uncertainty when models score the same subjects:"]
        for m in ("intercept_only", "accuracy", "params", "params_acc", "params_acc_hist",
                  "params_acc_lasso", "me", "params_acc_group"):
            if m in c.index:
                L.append(f"  {m:18s} LOO R^2 {c.loc[m, 'loo_r2']:+.3f} "
                         f"[{c.loc[m, 'loo_r2_se']:.3f}]   d_elpd vs accuracy "
                         f"{c.loc[m, 'delta_elpd_vs_accuracy']:+6.2f} "
                         f"+/- {c.loc[m, 'delta_elpd_vs_accuracy_se']:.2f}")
    for sn in ("all", "ASD_only"):
        pa = coefs[(coefs["sample"] == sn) & (coefs.model == "params_acc_hist")]
        if not len(pa):
            continue
        pa = pa.set_index("predictor")
        L += ["", f"Coefficients, params_acc_hist (horseshoe), sample = {sn}:"]
        for pr in ("accuracy", "p_rep_error", "v", "B", "a0", "tau", "w_corr", "w_err"):
            if pr in pa.index:
                r = pa.loc[pr]
                L.append(f"  {pr:12s} {r['mean']:+.3f} [{r.hdi_lo:+.3f}, {r.hdi_hi:+.3f}]  "
                         f"P(dir) {r.p_direction:.3f}  P(|beta|>{ROPE}) {r.p_abs_gt_rope:.3f}")
    L += [
        "",
        f"Sampling: {CHAINS} chains x {DRAWS} draws after {TUNE} warmup, target accept "
        f"{TARGET_ACCEPT}. Max R-hat {dg.max_rhat.max():.4f}, min bulk ESS "
        f"{dg.min_ess_bulk.min():.0f}, total divergences {int(dg.divergences.sum())}.",
        "",
        "Three cautions. (1) The group model is a CONFOUND CHECK, not a competitor: diagnostic "
        "group carries most of the composite's variance here (group means differ by roughly 45 "
        "points), and for PMS the diagnosis itself implies intellectual disability, so "
        "group -> Vineland is close to definitional. Its large LOO R^2 says the sample spans "
        "three populations, not that the accumulator explains adaptive function. (2) accuracy "
        "correlates about 0.6 with v, so at this n a model holding both splits one effect "
        "across two coefficients rather than estimating two. (3) A null here is partly a power "
        "statement: with n around 100 and effects near r = 0.2-0.3, interval width is of the "
        "same order as the effects themselves.",
    ]
    return "\n".join(L)


# ---- main ----
def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    numpyro.set_host_device_count(HOST_DEVICES)
    df = pd.read_csv(MERGED).dropna(
        subset=PARAMS + ["accuracy", "vabs_abc", "n_trials", HIST, "n_pairs_error"]).copy()
    n = len(df)
    print(f"n = {n}  {df.group.value_counts().to_dict()}  "
          f"chains={CHAINS} devices={HOST_DEVICES} draws={DRAWS} tune={TUNE}")

    def standardize(d: pd.DataFrame):
        """z-score y and predictors; measurement SDs are scaled by the same SD."""
        yy = ((d.vabs_abc - d.vabs_abc.mean()) / d.vabs_abc.std()).to_numpy(float)
        cc, xs, ss = [], [], []
        for c in PARAMS + ["accuracy", HIST]:
            sd = float(d[c].std())
            cc.append(c)
            xs.append(((d[c] - d[c].mean()) / sd).to_numpy(float))
            if c == "accuracy":
                se = np.sqrt(np.clip(d[c] * (1 - d[c]), 1e-12, None) / d.n_trials)
            elif c == HIST:
                se = np.sqrt(np.clip(d[c] * (1 - d[c]), 1e-12, None) / d.n_pairs_error)
            else:
                se = d[f"{c}_sd"]
            ss.append((se / sd).to_numpy(float))
        return yy, np.column_stack(xs), np.column_stack(ss), cc

    y, X, SE, cols = standardize(df)

    rel = pd.DataFrame({"predictor": cols,
                        "between_subject_sd": [float(df[c].std()) for c in cols],
                        "mean_measurement_sd_raw": [float(np.sqrt((SE[:, j] ** 2).mean())
                                                          * df[cols[j]].std())
                                                    for j in range(len(cols))],
                        "reliability": 1 - (SE ** 2).mean(axis=0)})
    rel.to_csv(os.path.join(OUTDIR, "reliability.csv"), index=False)
    print("\npredictor reliability (1 - measurement var / between-subject var):")
    print(rel.round(3).to_string(index=False))

    G = pd.get_dummies(df.group, drop_first=True)      # TD is the reference level
    i_par = list(range(len(PARAMS)))
    i_acc = len(PARAMS)
    i_hist = len(PARAMS) + 1
    i_pa = i_par + [i_acc]                              # params + accuracy
    i_pah = i_par + [i_acc, i_hist]                     # params + accuracy + history

    def suite(Xs, SEs, Gs, cs, full: bool):
        """Models to fit for one sample; `full` adds the lasso / me / group variants."""
        sp = [("intercept_only", None, [], {}),
              ("accuracy", Xs[:, [i_acc]], ["accuracy"], {"prior": "normal"}),
              ("params", Xs[:, i_par], PARAMS, {}),
              ("params_acc", Xs[:, i_pa], [cs[i] for i in i_pa], {}),
              ("params_acc_hist", Xs[:, i_pah], [cs[i] for i in i_pah], {})]
        if full:
            sp += [("params_acc_lasso", Xs[:, i_pa], [cs[i] for i in i_pa], {"prior": "lasso"}),
                   ("me", Xs[:, i_pa], [cs[i] for i in i_pa], {"se": SEs[:, i_pa]}),
                   ("params_acc_group",
                    np.column_stack([Xs[:, i_pa], Gs.to_numpy(float)]),
                    [cs[i] for i in i_pa] + [f"group[{c}]" for c in Gs.columns], {})]
        return sp

    samples = [("all", df, y, X, SE, G, True)]
    asd = df[df.group == "ASD"]
    if len(asd) >= 40:
        ya, Xa, SEa, _ = standardize(asd)
        samples.append(("ASD_only", asd, ya, Xa, SEa, None, False))

    coefs, comp, diags = [], [], []
    for sname, dsub, ysub, Xsub, SEsub, Gsub, full in samples:
        nn = len(ysub)
        print(f"\n########## sample={sname}  n={nn} ##########", flush=True)
        pointwise, rows = {}, []
        for name, Xm, names, kw in suite(Xsub, SEsub, Gsub, cols, full):
            print(f"  sampling {name} ...", flush=True)
            idata, mu, ss = fit(name, ysub, Xm, names, **kw)
            ct = coef_table(idata, name)
            if len(ct):
                ct.insert(0, "sample", sname)
                coefs.append(ct)
            diags.append({"sample": sname, **diag_row(name, idata)})
            r2, lo, hi = bayes_r2(mu, ss)
            loo = az.loo(idata, pointwise=True)
            pw = loo["loo_i"] if "loo_i" in loo.index else loo["elpd_i"]
            pointwise[name] = np.asarray(pw).ravel()
            rows.append({"sample": sname, "model": name, "n": nn,
                         "n_predictors": 0 if Xm is None else Xm.shape[1],
                         "bayes_r2": r2, "bayes_r2_lo95": lo, "bayes_r2_hi95": hi,
                         "elpd_loo": float(loo.elpd_loo), "elpd_loo_se": float(loo.se),
                         "p_loo": float(loo.p_loo),
                         "max_pareto_k": float(np.nanmax(np.asarray(loo.pareto_k)))})
            if sname == "all":
                idata.to_netcdf(os.path.join(OUTDIR, f"trace_{name}.nc"))

        cs_ = pd.DataFrame(rows)
        e0 = float(cs_.loc[cs_.model == "intercept_only", "elpd_loo"].iloc[0])
        ea = float(cs_.loc[cs_.model == "accuracy", "elpd_loo"].iloc[0])
        # LOO R^2 from elpd, relative to the intercept-only model.
        cs_["loo_r2"] = 1 - np.exp(-2 * (cs_.elpd_loo - e0) / nn)
        cs_["delta_elpd_vs_null"] = cs_.elpd_loo - e0
        cs_["delta_elpd_vs_accuracy"] = cs_.elpd_loo - ea
        # SE of elpd differences from paired pointwise terms.
        for ref, tag in (("intercept_only", "null"), ("accuracy", "accuracy")):
            d_se, d_z = [], []
            for m in cs_.model:
                d = pointwise[m] - pointwise[ref]
                se = float(np.sqrt(len(d)) * d.std(ddof=1)) if m != ref else 0.0
                d_se.append(se)
                d_z.append(float(d.sum() / se) if se > 0 else np.nan)
            cs_[f"delta_elpd_vs_{tag}_se"] = d_se
            cs_[f"delta_elpd_vs_{tag}_z"] = d_z
        cs_["loo_r2_se"] = (2 * cs_.delta_elpd_vs_null_se / nn
                            * np.exp(-2 * cs_.delta_elpd_vs_null / nn))
        comp.append(cs_)

    comp = pd.concat(comp, ignore_index=True)
    coefs = pd.concat(coefs, ignore_index=True)
    coefs.to_csv(os.path.join(OUTDIR, "coefficients.csv"), index=False)
    comp.to_csv(os.path.join(OUTDIR, "model_comparison.csv"), index=False)
    dg = pd.DataFrame(diags)
    dg.to_csv(os.path.join(OUTDIR, "diagnostics.csv"), index=False)
    make_figure(coefs, comp, os.path.join(OUTDIR, "fig_vabs_bayes"), FS)

    with open(os.path.join(OUTDIR, "manifest.json"), "w") as f:
        json.dump({"script": os.path.relpath(__file__, ROOT),
                   "run": datetime.now().isoformat(timespec="seconds"),
                   "input": {"path": MERGED, "sha256": sha256(MERGED)},
                   "n": n, "per_group": df.group.value_counts().to_dict(),
                   "outcome": "vabs_abc, standardized", "predictors": cols,
                   "sampler": {"draws": DRAWS, "tune": TUNE, "chains": CHAINS,
                               "target_accept": TARGET_ACCEPT, "seed": SEED,
                               "chain_method": CHAIN_METHOD, "host_devices": HOST_DEVICES},
                   "horseshoe": {"p0_expected_nonzero": P0, "slab_df": SLAB_DF,
                                 "slab_scale": SLAB_SCALE},
                   "rope": ROPE,
                   "notes": ["headline metrics are bayes_r2 and loo_r2; elpd is the mechanic "
                             "behind loo_r2 only",
                             "p_lapse excluded: unrecoverable in humans",
                             "measurement SD = stage-1 posterior SD for parameters, binomial SE "
                             "for accuracy",
                             "LOO scores the OUTCOME only, so every model is compared on the "
                             "same target even when x_obs enters the joint"]}, f, indent=2)

    cap = caption(df, comp, coefs, rel, dg)
    with open(os.path.join(OUTDIR, "caption.txt"), "w") as f:
        f.write(cap + "\n")

    print("\n=== model comparison ===")
    print(comp[["sample", "model", "n", "n_predictors", "bayes_r2", "loo_r2", "loo_r2_se",
                "delta_elpd_vs_accuracy", "delta_elpd_vs_accuracy_se",
                "delta_elpd_vs_accuracy_z", "max_pareto_k"]]
          .round(3).to_string(index=False))
    print("\n=== diagnostics (worst per sample) ===")
    print(dg.groupby("sample").agg(max_rhat=("max_rhat", "max"),
                                   min_ess_bulk=("min_ess_bulk", "min"),
                                   divergences=("divergences", "sum")).round(4).to_string())
    for sn in ("all", "ASD_only"):
        for mn in ("params_acc_hist", "params_acc"):
            t2 = coefs[(coefs["sample"] == sn) & (coefs.model == mn)]
            if not len(t2):
                continue
            t2 = t2.reindex(t2["mean"].abs().sort_values(ascending=False).index)
            print(f"\n=== coefficients: sample={sn}  model={mn} ===")
            print(t2[["predictor", "mean", "sd", "hdi_lo", "hdi_hi", "p_direction",
                      "p_abs_gt_rope"]].round(3).to_string(index=False))
    print(f"\nwrote {OUTDIR}/")


if __name__ == "__main__":
    main()
