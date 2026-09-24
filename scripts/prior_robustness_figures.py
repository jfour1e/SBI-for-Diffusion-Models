#!/usr/bin/env python
"""Figures comparing stage-2 conclusions under the v1 and v2 stage-1 priors
(contrast robustness, posterior precision, marmoset contrasts, parameter recovery).

Usage:
    PYTHONPATH=src python scripts/prior_robustness_figures.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUTDIR = os.environ.get("OUTDIR", "hierarchical/figures_prior_robustness")
DPI = int(os.environ.get("DPI", "300"))

# (label, v1 fit, v2 fit, v1 stage-1 dir, v2 stage-1 dir, unit-key columns)
ARMS = {
    "human": dict(
        v1="hierarchical/human_final_student_t",
        v2="hierarchical/human_v2ann_student_t_fixed",
        s1_v1="group_outputs_humans_final/all_subjects.csv",
        s1_v2="group_outputs_humans_v2ann/all_subjects.csv",
        keys=["subject"],
        contrasts=[("PMS", "TD"), ("ASD", "TD")],
    ),
    "marmoset": dict(
        v1="hierarchical/marmoset",
        v2="hierarchical/marmoset_v2ann2_student_t_fixed",
        s1_v1="group_outputs_ar_120k_anylen/all_animals_all_stages.csv",
        s1_v2="group_outputs_marmoset_v2ann2_cohortA/all_animals_all_stages.csv",
        keys=["animal", "stage"],
        contrasts=[("Shank3", "WT")],
    ),
}

PARAM_ORDER = ["a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"]
# plotted but excluded from the verdict tallies
UNINTERPRETABLE = ("p_lapse",)
PARAM_LABEL = {
    "a0": "$a_0$  start point",
    "v": "$v$  drift",
    "B": "$B$  boundary",
    "tau": r"$\tau$  non-decision t",
    "p_lapse": "$p_{lapse}$  lapse  (not interpretable)",
    "w_corr": "$w_{corr}$  post-correct",
    "w_err": "$w_{err}$  post-error",
}

SERIES = ["#2a78d6", "#eb6834"]
MARKERS = ["o", "^"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8983"
GRID = "#e3e2dd"
FLAG = "#b3261e"          # only for "verdict changed" -- a third semantic, used sparingly

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK_2,
    "axes.linewidth": 0.8,
})

PRIOR_LABEL = ["prior v1  (theoretical)", "prior v2  (empirical Bayes)"]


def _style(ax, *, xlabel):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel, color=INK_2)


def _save(fig, stem):
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUTDIR, f"{stem}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUTDIR}/{stem}.{{png,pdf,svg}}")


def _load(fit, kind, group, ref):
    """Contrast table for (group vs ref), indexed by param."""
    f = "group_mean_contrasts.csv" if kind == "mean" else "variability_contrasts.csv"
    t = pd.read_csv(os.path.join(fit, f))
    t = t[(t["group"] == group) & (t["reference"] == ref)]
    if kind != "mean":
        t = t[t["level"] == kind]
    return t.set_index("param")


def _series(ax, tables, *, null, logx, changed):
    """Two dodged forest series (v1, v2) over PARAM_ORDER."""
    off = [0.17, -0.17]
    for si, t in enumerate(tables):
        col, mk = SERIES[si], MARKERS[si]
        for pi, p in enumerate(PARAM_ORDER):
            if p not in t.index:
                continue
            r = t.loc[p]
            y = pi + off[si]
            sig = bool(r["excludes_zero"])
            lo, hi, md = r["lo95"], r["hi95"], r["median"]
            if logx:                       # log ratio -> fold change
                lo, hi, md = np.exp(lo), np.exp(hi), np.exp(md)
            ax.plot([lo, hi], [y, y], color=col, lw=2.0, solid_capstyle="round",
                    zorder=3, alpha=1.0 if sig else 0.62)
            ax.plot([md], [y], marker=mk, ms=6.4, color=col,
                    mfc=col if sig else SURFACE, mec=col, mew=1.7,
                    zorder=4, alpha=1.0 if sig else 0.8, linestyle="none")
    # mark rows whose verdict differs between arms
    for pi, p in enumerate(PARAM_ORDER):
        if p in UNINTERPRETABLE:
            ax.axhspan(pi - 0.42, pi + 0.42, color=GRID, alpha=0.75, zorder=1)
        if changed.get(p):
            ax.axhspan(pi - 0.42, pi + 0.42, color=FLAG, alpha=0.055, zorder=1)
            ax.plot([0.012], [pi], marker="s", ms=3.4, color=FLAG,
                    transform=ax.get_yaxis_transform(), clip_on=False, zorder=6)
    ax.axvline(null, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
    if logx:
        ax.set_xscale("log")
        ax.set_xticks([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}$\\times$"))
        ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(len(PARAM_ORDER) - 0.5, -0.5)
    ax.set_yticks(range(len(PARAM_ORDER)))


# ---- Figure 1: prior robustness ----
def figure_robustness():
    rows = []                                       # (species, group, ref)
    for sp, cfg in ARMS.items():
        for g, ref in cfg["contrasts"]:
            rows.append((sp, g, ref))

    fig, axes = plt.subplots(len(rows), 2, figsize=(9.6, 2.55 * len(rows)),
                             sharey=True, constrained_layout=True)
    axes = np.atleast_2d(axes)
    verdicts = []

    for ri, (sp, g, ref) in enumerate(rows):
        cfg = ARMS[sp]
        for kind in ("within",):          # tabulated, not plotted
            try:
                t1, t2 = (_load(cfg["v1"], kind, g, ref), _load(cfg["v2"], kind, g, ref))
            except Exception:
                continue
            for p in PARAM_ORDER:
                if p in t1.index and p in t2.index and p not in UNINTERPRETABLE:
                    s1 = bool(t1.loc[p, "excludes_zero"]); s2 = bool(t2.loc[p, "excludes_zero"])
                    verdicts.append(dict(species=sp, contrast=f"{g} vs {ref}", quantity=kind,
                                         param=p, sig_v1=s1, sig_v2=s2, changed=s1 != s2,
                                         median_v1=t1.loc[p, "median"],
                                         median_v2=t2.loc[p, "median"]))
        for ci, (kind, null, logx, xlab) in enumerate([
                ("mean", 0.0, False, "group mean contrast (unconstrained units)"),
                ("between", 1.0, True, "between-unit SD, fold change")]):
            t1 = _load(cfg["v1"], kind, g, ref)
            t2 = _load(cfg["v2"], kind, g, ref)
            changed = {}
            for p in PARAM_ORDER:
                if p in t1.index and p in t2.index:
                    s1, s2 = bool(t1.loc[p, "excludes_zero"]), bool(t2.loc[p, "excludes_zero"])
                    if p in UNINTERPRETABLE:
                        continue
                    changed[p] = s1 != s2
                    verdicts.append(dict(species=sp, contrast=f"{g} vs {ref}", quantity=kind,
                                         param=p, sig_v1=s1, sig_v2=s2, changed=s1 != s2,
                                         median_v1=t1.loc[p, "median"],
                                         median_v2=t2.loc[p, "median"]))
            ax = axes[ri, ci]
            _series(ax, [t1, t2], null=null, logx=logx, changed=changed)
            _style(ax, xlabel=xlab if ri == len(rows) - 1 else "")
            if ci == 0:
                ax.set_yticklabels([PARAM_LABEL[p] for p in PARAM_ORDER], color=INK)
                ax.set_title(f"{g} vs {ref}   ({sp}, n={_n_units(cfg)})",
                             loc="left", color=INK, fontweight="bold")
            else:
                ax.set_title("between-unit variability", loc="left", color=INK_2)

    handles = [Line2D([], [], color=SERIES[i], marker=MARKERS[i], ms=6.4, lw=2.0,
                      mfc=SERIES[i], mec=SERIES[i], label=PRIOR_LABEL[i]) for i in (0, 1)]
    handles += [
        Line2D([], [], color=INK_MUTED, marker="o", ms=6.4, mfc=INK_MUTED, mec=INK_MUTED,
               lw=0, label="95% CI excludes null"),
        Line2D([], [], color=INK_MUTED, marker="o", ms=6.4, mfc=SURFACE, mec=INK_MUTED,
               lw=0, label="includes null"),
        Line2D([], [], color=FLAG, marker="s", ms=4.5, lw=0, label="verdict differs between priors"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.055))
    fig.suptitle("Stage-1 prior sensitivity: mean contrasts are robust, "
                 "human variance contrasts are not",
                 x=0.005, ha="left", color=INK, fontweight="bold", fontsize=11.5)
    fig.text(0.005, -0.10,
             "Both arms share cohort, stage-2 hyperparameters (kappa=3.0, sigma_log_sd=0.5, "
             "LKJ(2), Student-t population) and MCMC settings; they differ only in which\n"
             "NPE produced the per-unit posteriors. Pink rows change significance verdict "
             "between arms: 3 of the 42 contrasts tallied, all of them human\n"
             "between-subject variances. The grey $p_{lapse}$ row is plotted but excluded "
             "from every tally -- its common-test $R^2$ is negative for humans (-0.240), so "
             "its posterior\nmean is worse than the prior mean and no contrast on it is "
             "interpretable. The v2 arms use the *_fixed fits, which divide out the prior "
             "the v2 networks were\nactually trained with; the as-shipped v2 fits divided "
             "out the v1 prior.",
             fontsize=7.4, color=INK_MUTED, va="top", transform=fig.transFigure)
    _save(fig, "prior_robustness")
    return pd.DataFrame(verdicts)


def _n_units(cfg):
    import json
    return json.load(open(os.path.join(cfg["v2"], "manifest.json")))["n_units"]


# ---- Figure 2: posterior precision ----
def figure_precision():
    fig, ax = plt.subplots(figsize=(6.4, 3.7), constrained_layout=True)
    rows = []
    for si, (sp, cfg) in enumerate(ARMS.items()):
        a = pd.read_csv(cfg["s1_v1"])
        b = pd.read_csv(cfg["s1_v2"])
        m = a.merge(b, on=cfg["keys"], suffixes=("_old", "_new"))
        for p in PARAM_ORDER:
            o, n = m[f"{p}_sd_old"].to_numpy(), m[f"{p}_sd_new"].to_numpy()
            ok = np.isfinite(o) & np.isfinite(n) & (o > 0)
            # median of per-unit ratios
            pct = 100.0 * (np.median(n[ok] / o[ok]) - 1.0)
            rows.append(dict(species=sp, param=p, pct=pct, n=int(ok.sum())))
    d = pd.DataFrame(rows)

    off = [0.17, -0.17]
    for si, sp in enumerate(ARMS):
        sub = d[d.species == sp].set_index("param")
        for pi, p in enumerate(PARAM_ORDER):
            y, val = pi + off[si], sub.loc[p, "pct"]
            ax.plot([0, val], [y, y], color=SERIES[si], lw=2.0, solid_capstyle="round", zorder=3)
            ax.plot([val], [y], marker=MARKERS[si], ms=6.4, color=SERIES[si],
                    mfc=SERIES[si], mec=SERIES[si], zorder=4, linestyle="none")
            ax.annotate(f"{val:+.0f}%", (val, y), xytext=(-6 if val < 0 else 6, 0),
                        textcoords="offset points", ha="right" if val < 0 else "left",
                        va="center", fontsize=7.4, color=INK_2)
    ax.axvline(0.0, color=INK_MUTED, lw=1.0, zorder=2)
    ax.set_ylim(len(PARAM_ORDER) - 0.5, -0.5)
    ax.set_yticks(range(len(PARAM_ORDER)))
    ax.set_yticklabels([PARAM_LABEL[p] for p in PARAM_ORDER], color=INK)
    ax.set_xlim(-70, 9)
    _style(ax, xlabel="median per-unit change in posterior SD, v1 $\\rightarrow$ v2")
    ax.set_title("Retrained networks are uniformly more precise", loc="left",
                 color=INK, fontweight="bold")
    n_h = d[d.species == "human"]["n"].max()
    n_m = d[d.species == "marmoset"]["n"].max()
    ax.legend(handles=[
        Line2D([], [], color=SERIES[0], marker=MARKERS[0], ms=6.4, lw=2.0,
               mfc=SERIES[0], label=f"human  ({n_h} subjects)"),
        Line2D([], [], color=SERIES[1], marker=MARKERS[1], ms=6.4, lw=2.0,
               mfc=SERIES[1], label=f"marmoset  ({n_m} cells)")],
        loc="upper left", frameon=False)
    _save(fig, "network_precision")
    return d


# ---- Figure 3: marmoset contrasts under v2 ----
def figure_marmoset():
    fit = ARMS["marmoset"]["v2"]
    g, ref = "Shank3", "WT"
    panels = [("mean", 0.0, False, "group mean contrast", "A   Group mean"),
              ("between", 1.0, True, "fold change in SD", "B   Between-animal SD"),
              ("within", 1.0, True, "fold change in SD", "C   Between-session SD")]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5), sharey=True,
                             constrained_layout=True)
    for ax, (kind, null, logx, xlab, title) in zip(axes, panels):
        t = _load(fit, kind, g, ref)
        for pi, p in enumerate(PARAM_ORDER):
            if p not in t.index:
                continue
            r = t.loc[p]
            sig = bool(r["excludes_zero"])
            lo, hi, md = r["lo95"], r["hi95"], r["median"]
            if logx:
                lo, hi, md = np.exp(lo), np.exp(hi), np.exp(md)
            col = SERIES[1]
            ax.plot([lo, hi], [pi, pi], color=col, lw=2.2, solid_capstyle="round",
                    zorder=3, alpha=1.0 if sig else 0.45)
            ax.plot([md], [pi], marker="o", ms=6.8, color=col,
                    mfc=col if sig else SURFACE, mec=col, mew=1.8,
                    zorder=4, alpha=1.0 if sig else 0.8, linestyle="none")
            if sig:
                txt = f"{md:.2f}$\\times$" if logx else f"{md:+.3f}"
                ax.annotate(txt, (hi, pi), xytext=(6, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=7.4, color=INK_2)
        ax.axvline(null, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
        if logx:
            ax.set_xscale("log")
            ax.set_xticks([0.75, 1.0, 1.5, 2.0])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: f"{v:g}$\\times$"))
            ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(len(PARAM_ORDER) - 0.5, -0.5)
        ax.set_yticks(range(len(PARAM_ORDER)))
        _style(ax, xlabel=xlab)
        ax.set_title(title, loc="left", color=INK, fontweight="bold")
    axes[0].set_yticklabels([PARAM_LABEL[p] for p in PARAM_ORDER], color=INK)
    import json
    m = json.load(open(os.path.join(fit, "manifest.json")))
    fig.suptitle(f"Shank3 vs WT marmosets  —  {m['n_units']} sessions, "
                 f"{m['n_animals']} animals, three-level fit",
                 x=0.005, ha="left", color=INK, fontweight="bold", fontsize=11.5)
    fig.legend(handles=[
        Line2D([], [], color=SERIES[1], marker="o", ms=6.8, mfc=SERIES[1], lw=2.2,
               label="95% CI excludes null"),
        Line2D([], [], color=SERIES[1], marker="o", ms=6.8, mfc=SURFACE, mec=SERIES[1],
               lw=2.2, label="includes null")],
        loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    _save(fig, "marmoset_contrasts")


# ---- Figure 4: marmoset group x stage contrasts ----
STAGES = ["100-0", "90-10", "80-20", "70-30", "60-40", "randomProb"]
STAGE_LABEL = ["100-0", "90-10", "80-20", "70-30", "60-40", "rand"]


def figure_per_stage():
    fits = [ARMS["marmoset"]["v1"], ARMS["marmoset"]["v2"]]
    tabs = [pd.read_csv(os.path.join(f, "per_stage_contrasts.csv")).set_index(["stage", "param"])
            for f in fits]
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.4), constrained_layout=True)
    axes = axes.ravel()
    x = np.arange(len(STAGES))
    for pi, param in enumerate(PARAM_ORDER):
        ax = axes[pi]
        for si, t in enumerate(tabs):
            col, mk = SERIES[si], MARKERS[si]
            xs = x + (0.11 if si == 0 else -0.11)
            med = np.array([t.loc[(st, param), "median"] for st in STAGES])
            lo = np.array([t.loc[(st, param), "lo95"] for st in STAGES])
            hi = np.array([t.loc[(st, param), "hi95"] for st in STAGES])
            sig = np.array([bool(t.loc[(st, param), "excludes_zero"]) for st in STAGES])
            ax.plot(xs, med, color=col, lw=1.3, alpha=0.85, zorder=3)
            ax.vlines(xs, lo, hi, color=col, lw=1.7, alpha=0.5, zorder=2)
            for k in range(len(STAGES)):
                ax.plot([xs[k]], [med[k]], marker=mk, ms=5.6, color=col,
                        mfc=col if sig[k] else SURFACE, mec=col, mew=1.5,
                        zorder=4, linestyle="none")
        ax.axhline(0.0, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        # shade the randomProb column
        ax.axvspan(len(STAGES) - 1.5, len(STAGES) - 0.4, color=GRID, alpha=0.55, zorder=0)
        ax.set_title(PARAM_LABEL[param], loc="left", color=INK, fontsize=9.2)
        ax.set_xticks(x)
        ax.set_xticklabels(STAGE_LABEL, rotation=45, ha="right")
        ax.set_xlim(-0.5, len(STAGES) - 0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        if pi % 4 == 0:
            ax.set_ylabel("Shank3 $-$ WT", color=INK_2)
    axes[-1].axis("off")
    axes[-1].legend(handles=[
        Line2D([], [], color=SERIES[i], marker=MARKERS[i], ms=5.6, lw=1.3,
               mfc=SERIES[i], label=PRIOR_LABEL[i]) for i in (0, 1)] + [
        Line2D([], [], color=INK_MUTED, marker="o", ms=5.6, lw=0, mfc=INK_MUTED,
               label="95% CI excludes 0"),
        Line2D([], [], color=INK_MUTED, marker="o", ms=5.6, lw=0, mfc=SURFACE,
               mec=INK_MUTED, label="includes 0"),
        matplotlib.patches.Patch(facecolor=GRID, edgecolor="none",
                                 label="no stimulus signal")],
        loc="center", frameon=False, fontsize=8.4)
    fig.suptitle("Shank3 vs WT diverges with task difficulty — the effect the "
                 "stage-averaged contrast hides",
                 x=0.005, ha="left", color=INK, fontweight="bold", fontsize=11.5)
    fig.text(0.005, -0.055,
             "Per-stage group contrast, both prior arms overlaid. $w_{err}$ rises "
             "monotonically from ~0 on the easiest condition to its largest value on the "
             "hardest, in BOTH arms;\nthe marginal contrast reported in "
             "group_mean_contrasts.csv is the average of these six points "
             "(+0.039 for $w_{err}$), which understates the hard-stage effect\ntwo-fold. "
             "Stage ordering is by pulse-side probability; randomProb carries no signal and "
             "is not a difficulty level. 2/42 verdicts differ across priors.",
             fontsize=7.4, color=INK_MUTED, va="top", transform=fig.transFigure)
    _save(fig, "marmoset_per_stage")


# ---- Figure 5: parameter recovery on the common test set ----
COMMON = {"marmoset": "common_test_outputs/marmoset_v1_v2/common_test_comparison.json",
          "human": "common_test_outputs/human_v1_v2/common_test_comparison.json"}


def figure_recovery():
    import json
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True, constrained_layout=True)
    for ax, (sp, f) in zip(axes, COMMON.items()):
        d = json.load(open(f))
        keys = list(d["models"].keys())
        for si, k in enumerate(keys):
            rec = d["models"][k]["recovery"]
            col, mk = SERIES[si], MARKERS[si]
            ys = [pi + (0.16 if si == 0 else -0.16) for pi in range(len(PARAM_ORDER))]
            xs = [max(rec[p]["r2"], -0.35) for p in PARAM_ORDER]   # clamp for display only
            for pi, (x_, y_) in enumerate(zip(xs, ys)):
                ax.plot([0, x_], [y_, y_], color=col, lw=1.9,
                        solid_capstyle="round", zorder=3)
                ax.plot([x_], [y_], marker=mk, ms=6.0, color=col, mfc=col, mec=col,
                        zorder=4, linestyle="none")
            # true value annotated where the bar is clamped
            for pi, p in enumerate(PARAM_ORDER):
                r2 = rec[p]["r2"]
                if r2 < -0.35:
                    ax.annotate(f"{r2:.2f}", (-0.35, ys[pi]), xytext=(-5, 0),
                                textcoords="offset points", ha="right", va="center",
                                fontsize=7.0, color=col)
        ax.axvline(0.0, color=INK_MUTED, lw=1.0, zorder=2)
        ax.axvline(0.8, color=INK_MUTED, lw=0.9, ls=(0, (2, 3)), zorder=2)
        ax.set_ylim(len(PARAM_ORDER) - 0.5, -0.5)
        ax.set_yticks(range(len(PARAM_ORDER)))
        ax.set_xlim(-0.58, 1.04)
        _style(ax, xlabel="$R^2$ of posterior mean vs true $\\theta$")
        ax.set_title(f"{sp}   (n={d['n_test_sessions']})", loc="left",
                     color=INK, fontweight="bold")
    axes[0].set_yticklabels([PARAM_LABEL[p] for p in PARAM_ORDER], color=INK)
    fig.legend(handles=[
        Line2D([], [], color=SERIES[0], marker=MARKERS[0], ms=6.0, lw=1.9,
               mfc=SERIES[0], label=PRIOR_LABEL[0]),
        Line2D([], [], color=SERIES[1], marker=MARKERS[1], ms=6.0, lw=1.9,
               mfc=SERIES[1], label=PRIOR_LABEL[1]),
        Line2D([], [], color=INK_MUTED, lw=0.9, ls=(0, (2, 3)), label="$R^2=0.8$")],
        loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.10))
    fig.suptitle("$v$ and $B$ were the degraded pair and are now recovered; "
                 "$p_{lapse}$ still is not",
                 x=0.005, ha="left", color=INK, fontweight="bold", fontsize=11.5)
    fig.text(0.005, -0.155,
             "Common test set of real fitted $\\theta$, raw units — a prior change cannot "
             "move the yardstick. Marmoset $v$ rose 0.64 $\\rightarrow$ 0.89 and $B$ "
             "0.86 $\\rightarrow$ 0.97.\nHuman $p_{lapse}$ stays NEGATIVE "
             "($-4.19 \\rightarrow -0.24$): the posterior mean is worse than the prior "
             "mean, so that parameter carries no information and should not be interpreted.\n"
             "Bars are clamped at $-0.35$ for display; true values are labelled.",
             fontsize=7.4, color=INK_MUTED, va="top", transform=fig.transFigure)
    _save(fig, "recovery_common_test")


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    print("=== prior robustness figures ===")
    v = figure_robustness()
    d = figure_precision()
    figure_marmoset()
    figure_per_stage()
    figure_recovery()
    v.to_csv(os.path.join(OUTDIR, "robustness_table.csv"), index=False)
    ch = v[v.changed]
    print(f"\n  verdict changed on {len(ch)}/{len(v)} contrasts:")
    for _, r in ch.iterrows():
        print(f"    {r.species:9s} {r.contrast:12s} {r.quantity:8s} {r.param:8s} "
              f"v1={'sig' if r.sig_v1 else '  -'} v2={'sig' if r.sig_v2 else '  -'}")
    print("\n  median posterior SD change (%):")
    print(d.pivot(index="param", columns="species", values="pct")
           .reindex(PARAM_ORDER).round(1).to_string())
