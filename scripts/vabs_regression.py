#!/usr/bin/env python
"""Bayesian regression of the VABS composite on each task measure: pooled, and a separate
fit within each diagnostic group. x and y are z-scored on the pooled sample.

Per fit: y ~ Normal(alpha + beta x, sigma), alpha, beta ~ N(0, 1), sigma ~ HalfNormal(1).

Usage: PYTHONPATH=src .venv/bin/python scripts/vabs_regression.py
Out:   figures_vabs/human_vabs_regression{,_by_group}.{png,svg,pdf} + _tests.csv, _caption.txt,
       _manifest.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from datetime import datetime

import arviz as az
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from model_param_figures import GROUP_COLOR, INK, OKABE_ITO, SURFACE, sha256  # noqa: E402
from vabs_figure import MEASURES, SHORT, XLABEL, _letter, _style  # noqa: E402

MERGED = os.environ.get("MERGED_CSV", os.path.join(ROOT, "vabs_outputs/subjects_merged.csv"))
OUTDIR = os.environ.get("OUTDIR", os.path.join(ROOT, "figures_vabs"))
FS = float(os.environ.get("FONT_SCALE", 1.6))
CHAINS = int(os.environ.get("CHAINS", 4))
WARMUP = int(os.environ.get("WARMUP", 1000))
DRAWS = int(os.environ.get("DRAWS", 2000))
SEED = 0
GROUP_ORDER = ["TD", "ASD", "PMS"]
PRIOR = {"alpha": "Normal(0, 1)", "beta": "Normal(0, 1)", "sigma": "HalfNormal(1)"}


def linreg(x, y=None):
    alpha = numpyro.sample("alpha", dist.Normal(0.0, 1.0))
    beta = numpyro.sample("beta", dist.Normal(0.0, 1.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    numpyro.sample("y", dist.Normal(alpha + beta * x, sigma), obs=y)


def fit(x, y, seed, target_accept=0.8):
    """Posterior draws (flattened over chains) plus convergence diagnostics."""
    mcmc = MCMC(NUTS(linreg, target_accept_prob=target_accept), num_warmup=WARMUP, num_samples=DRAWS, num_chains=CHAINS,
                chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), x=jnp.asarray(x), y=jnp.asarray(y))
    idata = az.from_numpyro(mcmc)
    s = az.summary(idata, var_names=["alpha", "beta", "sigma"])
    post = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    # Bayesian R^2 (Gelman et al. 2019)
    mu = post["alpha"][:, None] + post["beta"][:, None] * x[None]
    vf = mu.var(1)
    post["r2"] = vf / (vf + post["sigma"] ** 2)
    return post, dict(rhat=float(s.r_hat.max()), ess=float(s.ess_bulk.min()),
                      div=int(idata.sample_stats.diverging.sum()))


def hdi(a):
    lo, hi = az.hdi(np.asarray(a), hdi_prob=0.95)
    return float(lo), float(hi)


def pdir(a):
    return float(max((a > 0).mean(), (a < 0).mean()))


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_csv(MERGED).dropna(subset=MEASURES + ["vabs_abc", "group"])
    df = df[df.group.isin(GROUP_ORDER)].reset_index(drop=True)
    ym, ys = df.vabs_abc.mean(), df.vabs_abc.std(ddof=1)
    yz = ((df.vabs_abc - ym) / ys).to_numpy(float)

    rows, fits, diag = [], {}, []
    seed = SEED
    for m in MEASURES:
        xm, xs = df[m].mean(), df[m].std(ddof=1)
        xz = ((df[m] - xm) / xs).to_numpy(float)
        post = {}
        for scope in ["pooled"] + GROUP_ORDER:
            keep = np.ones(len(df), bool) if scope == "pooled" else (df.group == scope).to_numpy()
            post[scope], d = fit(xz[keep], yz[keep], seed)
            seed += 1
            diag.append({"measure": m, "scope": scope, **d})
        fits[m] = dict(xm=xm, xs=xs, post=post)
        r = {"measure": m}
        for scope in ["pooled"] + GROUP_ORDER:
            b = post[scope]["beta"]
            lo, hi = hdi(b)
            n = len(df) if scope == "pooled" else int((df.group == scope).sum())
            r.update({f"n_{scope}": n, f"slope_{scope}": float(b.mean()),
                      f"slope_{scope}_lo": lo, f"slope_{scope}_hi": hi,
                      f"pdir_{scope}": pdir(b), f"r2_{scope}": float(post[scope]["r2"].mean())})
        for g, h in itertools.combinations(GROUP_ORDER, 2):
            dlt = post[h]["beta"] - post[g]["beta"]
            lo, hi = hdi(dlt)
            r.update({f"diff_{h}_{g}": float(dlt.mean()), f"diff_{h}_{g}_lo": lo,
                      f"diff_{h}_{g}_hi": hi})
        rows.append(r)
        print(f"{m:9s} " + "  ".join(
            f"{s} {r[f'slope_{s}']:+.2f} [{r[f'slope_{s}_lo']:+.2f},{r[f'slope_{s}_hi']:+.2f}]"
            for s in ["pooled"] + GROUP_ORDER), flush=True)
    t = pd.DataFrame(rows)
    dg = pd.DataFrame(diag)
    t.to_csv(os.path.join(OUTDIR, "human_vabs_regression_tests.csv"), index=False)
    print(f"max R-hat {dg.rhat.max():.4f}, min bulk ESS {dg.ess.min():.0f}, "
          f"divergences {dg['div'].sum()}")

    draw(df, fits, t, ym, ys, by_group=False)
    draw(df, fits, t, ym, ys, by_group=True)
    with open(os.path.join(OUTDIR, "human_vabs_regression_caption.txt"), "w") as f:
        f.write(caption(df, t, dg) + "\n")
    with open(os.path.join(OUTDIR, "human_vabs_regression_manifest.json"), "w") as f:
        json.dump({"script": os.path.relpath(__file__, ROOT),
                   "run": datetime.now().isoformat(timespec="seconds"),
                   "input": {"path": MERGED, "sha256": sha256(MERGED)}, "n": len(df),
                   "per_group": df.group.value_counts().to_dict(), "measures": MEASURES,
                   "priors_z_scale": PRIOR, "chains": CHAINS, "warmup": WARMUP,
                   "draws": DRAWS, "seed": SEED, "max_rhat": float(dg.rhat.max()),
                   "min_ess_bulk": float(dg.ess.min()), "divergences": int(dg["div"].sum())},
                  f, indent=2)


def _band(a, post, xs_raw, xm, xs, ym, ys, color, lw, alpha, fs, line_color=None):
    xz = (xs_raw - xm) / xs
    mu = post["alpha"][:, None] + post["beta"][:, None] * xz[None]
    lo, hi = np.quantile(mu, [0.025, 0.975], axis=0)
    a.fill_between(xs_raw, ym + ys * lo, ym + ys * hi, color=color, alpha=alpha,
                   linewidth=0, zorder=1)
    a.plot(xs_raw, ym + ys * mu.mean(0), color=line_color or color, lw=lw * fs, zorder=4)


def draw(df, fits, t, ym, ys, by_group: bool) -> None:
    fs = FS
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 4, figsize=(9.8 * fs ** 0.55, 4.9 * fs ** 0.55))
    ax = axes.ravel()
    ts = t.set_index("measure")
    ylim = (df.vabs_abc.min() - 6, df.vabs_abc.max() + 14)
    for k, m in enumerate(MEASURES):
        a, f = ax[k], fits[m]
        _style(a, fs)
        _letter(a, k, fs)
        for g in GROUP_ORDER:
            d = df[df.group == g]
            a.scatter(d[m], d.vabs_abc, s=7.0 * fs ** 0.7, color=GROUP_COLOR[g],
                      alpha=0.6 if by_group else 0.85, linewidth=0, zorder=2)
        if by_group:
            for g in GROUP_ORDER:
                d = df[df.group == g]
                xg = np.linspace(d[m].min(), d[m].max(), 60)
                _band(a, f["post"][g], xg, f["xm"], f["xs"], ym, ys, GROUP_COLOR[g],
                      1.3, 0.15, fs)
        else:
            xs_raw = np.linspace(df[m].min(), df[m].max(), 100)
            _band(a, f["post"]["pooled"], xs_raw, f["xm"], f["xs"], ym, ys,
                  OKABE_ITO["gray"], 1.0, 0.25, fs, line_color=INK)
            a.text(0.04, 0.965, f"$\\beta$ = {ts.loc[m, 'slope_pooled']:+.2f}, "
                   f"$R^2$ = {ts.loc[m, 'r2_pooled']:.2f}", transform=a.transAxes,
                   fontsize=6.0 * fs, color=INK, va="top", ha="left", zorder=5,
                   bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2, alpha=0.85))
        a.set_ylim(*ylim)
        a.set_xlabel(XLABEL[m], fontsize=7.5 * fs, color=INK, labelpad=1.5 * fs)
        if k % 4 == 0:
            a.set_ylabel("VABS composite", fontsize=7.5 * fs, color=INK)

    a = ax[7]
    _style(a, fs)
    _letter(a, 7, fs)
    ypos = np.arange(len(MEASURES))[::-1]
    a.axvline(0, color=INK, lw=0.6 * fs, ls=(0, (3, 3)), zorder=1)
    scopes = GROUP_ORDER if by_group else ["pooled"]
    for i, s in enumerate(scopes):
        dy = [0.24, 0.0, -0.24][i] if by_group else 0.0
        col = GROUP_COLOR[s] if by_group else INK
        a.hlines(ypos + dy, t[f"slope_{s}_lo"], t[f"slope_{s}_hi"],
                 color=col if by_group else OKABE_ITO["gray"], lw=(0.9 if by_group else 1.0) * fs,
                 zorder=2)
        a.scatter(t[f"slope_{s}"], ypos + dy, s=(12 if by_group else 22) * fs ** 0.7,
                  color=col, zorder=3)
    lo_all = min(t[f"slope_{s}_lo"].min() for s in scopes)
    hi_all = max(t[f"slope_{s}_hi"].max() for s in scopes)
    a.set_yticks(ypos, [SHORT[m] for m in MEASURES], fontsize=7.0 * fs, color=INK)
    a.set_xlim(lo_all - 0.08, hi_all + 0.08)
    a.set_xlabel(r"standardized slope $\beta$", fontsize=7.5 * fs, color=INK, labelpad=1.5 * fs)

    handles = [plt.Line2D([], [], marker="o", ls="-" if by_group else "", color=GROUP_COLOR[g],
                          markersize=3.6 * fs ** 0.7, lw=1.3 * fs if by_group else 0,
                          label=f"{g} (n={int((df.group == g).sum())})") for g in GROUP_ORDER]
    if not by_group:
        handles.append(plt.Line2D([], [], color=INK, lw=1.0 * fs, label="pooled fit"))
    fig.legend(handles=handles, fontsize=6.3 * fs, frameon=False, ncol=len(handles),
               loc="lower center", bbox_to_anchor=(0.5, -0.035), handletextpad=0.5,
               columnspacing=1.6)
    fig.tight_layout(h_pad=2.4 * fs, w_pad=1.9 * fs)
    name = "human_vabs_regression_by_group" if by_group else "human_vabs_regression"
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(OUTDIR, f"{name}.{ext}"), dpi=600, facecolor=SURFACE,
                    bbox_inches="tight")
    plt.close(fig)


def caption(df, t, dg) -> str:
    n = ", ".join(f"{g} {int((df.group == g).sum())}" for g in GROUP_ORDER)
    L = ["Vineland-3 Adaptive Behavior Composite regressed on each task measure, humans, "
         f"n = {len(df)} ({n}). One Bayesian linear regression per measure (A-G: $a_0$, $v$, "
         "$B$, $\\tau$, $w_{corr}$, $w_{err}$, accuracy). x and y are z-scored on the pooled "
         "sample for fitting, so every slope is in the same standardized units, and drawn in "
         "raw units. Priors on the z scale: intercept and slope Normal(0, 1), residual SD "
         f"HalfNormal(1). NUTS, {CHAINS} chains x {DRAWS} draws after {WARMUP} warm-up; max "
         f"R-hat {dg.rhat.max():.3f}, {int(dg['div'].sum())} divergences.", "",
         "human_vabs_regression: one fit over all subjects, ignoring group. Line = posterior "
         "mean, band = 95% interval of the mean. Panel H: posterior mean slope, 95% HDI. "
         "R^2 is the Bayesian R^2.", "",
         "human_vabs_regression_by_group: an independent fit within each diagnostic group (no "
         "pooling across groups), drawn over that group's x range with its 95% band. Panel H: "
         "each group's slope with 95% HDI.", "",
         f"PMS has {int((df.group == 'PMS').sum())} subjects; its lines and intervals are "
         "descriptive and a single subject can move them.", ""]
    for _, r in t.iterrows():
        L.append(f"  {r.measure:9s} " + "; ".join(
            f"{s} {r[f'slope_{s}']:+.2f} [{r[f'slope_{s}_lo']:+.2f}, {r[f'slope_{s}_hi']:+.2f}] "
            f"P(dir) {r[f'pdir_{s}']:.3f}" for s in ["pooled"] + GROUP_ORDER))
        L.append("            slope differences: " + "; ".join(
            f"{h}-{g} {r[f'diff_{h}_{g}']:+.2f} [{r[f'diff_{h}_{g}_lo']:+.2f}, "
            f"{r[f'diff_{h}_{g}_hi']:+.2f}]"
            for g, h in itertools.combinations(GROUP_ORDER, 2)))
    L += ["", "p_lapse is not shown (unrecoverable in humans)."]
    return "\n".join(L)


if __name__ == "__main__":
    main()
