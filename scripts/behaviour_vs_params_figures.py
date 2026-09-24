"""Figures comparing behavioural group contrasts with model-parameter contrasts
(unit of analysis, PPC group delta, derived v*B / B/v contrasts, power).

Usage: PYTHONPATH=src .venv/bin/python scripts/behaviour_vs_params_figures.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

IN = os.environ.get("INDIR", "hierarchical/behaviour_vs_params")
OUTDIR = os.environ.get("OUTDIR", "hierarchical/behaviour_vs_params")
DPI = int(os.environ.get("DPI", "300"))

SERIES = ["#2a78d6", "#eb6834"]
MARKERS = ["o", "^", "s"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8983"
GRID = "#e3e2dd"
FLAG = "#b3261e"

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8.5, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": INK_2, "axes.linewidth": 0.8,
})

STAT_LABEL = {"accuracy": "accuracy", "mean_rt": "mean RT (s)",
              "sd_rt": "SD of RT (s)", "mean_log_rt": "mean log RT"}
LEVEL_LABEL = {"trial": "trial level  (n = 10$^4$-10$^5$)",
               "unit": "session / subject level",
               "subject": "animal / subject level  (the stage-2 unit)"}
STAGES = ["100-0", "90-10", "80-20", "70-30", "60-40", "randomProb"]
PARAM_LABEL = {"a0": "$a_0$", "v": "$v$", "B": "$B$", "tau": r"$\tau$",
               "p_lapse": "$p_{lapse}$", "w_corr": "$w_{corr}$", "w_err": "$w_{err}$",
               "log(v*B)": r"$\log(vB)$  [accuracy]",
               "log(B/v)": r"$\log(B/v)$  [RT]"}


def _style(ax, *, xlabel=None, ylabel=None, axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if axis == "x":
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    ax.grid(axis=axis, color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2)


def _save(fig, stem):
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUTDIR, f"{stem}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUTDIR}/{stem}.{{png,pdf,svg}}")


def fig_unit_of_analysis() -> None:
    t = pd.read_csv(os.path.join(IN, "behaviour_group_tests.csv"))
    stats = ["accuracy", "mean_log_rt"]
    contrasts = [("human", None, "ASD"), ("human", None, "PMS")] + \
                [("marmoset", s, "Shank3") for s in STAGES]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.6))
    levels = ["trial", "unit", "subject"]
    for ax, stat in zip(axes, stats):
        ylab = []
        for ci, (sp, stage, grp) in enumerate(contrasts):
            sub = t[(t.species == sp) & (t.statistic == stat) & (t.group == grp)]
            sub = sub[sub.stage.isna()] if stage is None else sub[sub.stage == stage]
            for li, lev in enumerate(levels):
                r = sub[sub.level == lev]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = ci + 0.24 - 0.24 * li
                sig = bool(r["p"] < 0.05)
                col = SERIES[0] if li == 0 else (SERIES[1] if li == 2 else INK_MUTED)
                ax.plot([r.delta - 1.96 * r.se, r.delta + 1.96 * r.se], [y, y],
                        color=col, lw=2.0, solid_capstyle="round", zorder=3,
                        alpha=1.0 if sig else 0.5)
                ax.plot([r.delta], [y], marker=MARKERS[li], ms=5.6, color=col,
                        mec=col, mfc=col if sig else SURFACE, zorder=4)
            ylab.append(f"{grp} " + (f"· {stage}" if stage else "· all"))
        ax.axvline(0, color=INK, lw=0.9, zorder=2)
        ax.set_yticks(range(len(contrasts)))
        ax.set_yticklabels(ylab)
        ax.set_ylim(-0.6, len(contrasts) - 0.4)
        ax.invert_yaxis()
        _style(ax, xlabel=f"group difference in {STAT_LABEL[stat]}  "
                          "(non-reference $-$ reference)")
        ax.set_title(STAT_LABEL[stat], color=INK)
    handles = [Line2D([], [], color=SERIES[0], marker="o", lw=2, label=LEVEL_LABEL["trial"]),
               Line2D([], [], color=INK_MUTED, marker="^", lw=2, label=LEVEL_LABEL["unit"]),
               Line2D([], [], color=SERIES[1], marker="s", lw=2,
                      label=LEVEL_LABEL["subject"])]
    axes[0].legend(handles=handles, loc="upper center",
                   bbox_to_anchor=(1.05, -0.13), ncol=3, frameon=False)
    fig.suptitle("The same behavioural contrast, three units of analysis\n"
                 "filled marker = p < 0.05; bars are 95% CIs", color=INK, fontsize=11)
    fig.tight_layout()
    _save(fig, "fig_unit_of_analysis")


def fig_ppc_group_delta() -> None:
    parts = []
    for sp in ("human", "marmoset"):
        p = os.path.join(IN, f"ppc_group_delta_{sp}.csv")
        if os.path.exists(p):
            parts.append(pd.read_csv(p))
    if not parts:
        print("  (no PPC tables yet, skipping fig_ppc_group_delta)")
        return
    t = pd.concat(parts, ignore_index=True)
    t = t[t.level == "unit"]
    stats = ["accuracy", "mean_log_rt", "mean_rt", "sd_rt"]
    fig, axes = plt.subplots(1, len(stats), figsize=(15.0, 5.4))
    rows = [("human", "nan", "ASD"), ("human", "nan", "PMS")] + \
           [("marmoset", s, "Shank3") for s in STAGES]
    for ax, stat in zip(axes, stats):
        ylab = []
        for ci, (sp, stage, grp) in enumerate(rows):
            sub = t[(t.species == sp) & (t.statistic == stat) & (t.group == grp)]
            sub = (sub[sub.stage.isna()] if stage == "nan" else sub[sub.stage == stage])
            if sub.empty:
                ylab.append("")
                continue
            r = sub.iloc[0]
            ax.plot([r.ppc_delta_lo95, r.ppc_delta_hi95], [ci, ci], color=SERIES[1],
                    lw=2.4, solid_capstyle="round", zorder=3, alpha=0.85)
            ax.plot([r.ppc_delta_median], [ci], marker="^", ms=6.0, color=SERIES[1],
                    zorder=4)
            ax.plot([r.obs_delta], [ci], marker="o", ms=6.4, color=SERIES[0],
                    mec=SERIES[0], mfc=SERIES[0], zorder=5)
            ylab.append(f"{grp} " + (f"· {stage}" if stage != "nan" else "· all"))
        ax.axvline(0, color=INK, lw=0.9, zorder=2)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(ylab if ax is axes[0] else [""] * len(rows))
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.invert_yaxis()
        _style(ax, xlabel=f"$\\Delta$ {STAT_LABEL[stat]}")
        ax.set_title(STAT_LABEL[stat], color=INK)
    axes[0].legend(handles=[
        Line2D([], [], color=SERIES[0], marker="o", lw=0, label="observed"),
        Line2D([], [], color=SERIES[1], marker="^", lw=2,
               label="posterior predictive (95%)")], loc="lower left", frameon=False)
    fig.suptitle("Observed vs posterior-predicted group difference "
                 "(session/subject level, model simulated on each unit's real pulses)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    _save(fig, "fig_ppc_group_delta")


def fig_derived_contrasts() -> None:
    t = pd.read_csv(os.path.join(IN, "derived_contrasts.csv"))
    show = ["v", "B", "log(v*B)", "log(B/v)"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    panels = [("human", "MARGINAL", "ASD", "human  ASD $-$ TD"),
              ("human", "MARGINAL", "PMS", "human  PMS $-$ TD"),
              ("marmoset", None, "Shank3", "marmoset  Shank3 $-$ WT, per stage")]
    for ax, (sp, stage, grp, title) in zip(axes, panels):
        if sp == "human":
            sub = t[(t.species == sp) & (t.stage == stage) & (t.group == grp)]
            for pi, q in enumerate(show):
                r = sub[sub.quantity == q]
                if r.empty:
                    continue
                r = r.iloc[0]
                # grey = single parameter, blue = log(v*B), orange = log(B/v)
                col = {"log(v*B)": SERIES[0], "log(B/v)": SERIES[1]}.get(q, INK_MUTED)
                mk = {"log(v*B)": "o", "log(B/v)": "^"}.get(q, "s")
                sig = bool(r.excludes_zero)
                ax.plot([r.lo95, r.hi95], [pi, pi], color=col, lw=2.4,
                        solid_capstyle="round", alpha=1.0 if sig else 0.55, zorder=3)
                ax.plot([r["median"]], [pi], marker=mk, ms=6.4, color=col,
                        mfc=col if sig else SURFACE, mec=col, zorder=4)
            ax.set_yticks(range(len(show)))
            ax.set_yticklabels([PARAM_LABEL[q] for q in show])
            ax.set_ylim(-0.6, len(show) - 0.4)
        else:
            sub = t[(t.species == sp) & (t.group == grp)]
            for qi, q in enumerate(["log(v*B)", "log(B/v)"]):
                col = SERIES[qi]
                xs, ys, lo, hi, sig = [], [], [], [], []
                for si, s in enumerate(STAGES):
                    r = sub[(sub.stage == s) & (sub.quantity == q)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    ys.append(si + (0.14 if qi == 0 else -0.14))
                    xs.append(r["median"]); lo.append(r.lo95); hi.append(r.hi95)
                    sig.append(bool(r.excludes_zero))
                for x, y, l, h, sg in zip(xs, ys, lo, hi, sig):
                    ax.plot([l, h], [y, y], color=col, lw=2.4, solid_capstyle="round",
                            alpha=1.0 if sg else 0.55, zorder=3)
                    ax.plot([x], [y], marker=MARKERS[qi], ms=6.2, color=col,
                            mfc=col if sg else SURFACE, mec=col, zorder=4)
            ax.set_yticks(range(len(STAGES)))
            ax.set_yticklabels(STAGES)
            ax.set_ylim(-0.6, len(STAGES) - 0.4)
            ax.legend(handles=[
                Line2D([], [], color=INK_MUTED, marker="s", lw=2, label="single parameter"),
                Line2D([], [], color=SERIES[0], marker="o", lw=2, label=PARAM_LABEL["log(v*B)"]),
                Line2D([], [], color=SERIES[1], marker="^", lw=2, label=PARAM_LABEL["log(B/v)"]),
            ], loc="upper center", bbox_to_anchor=(-0.75, -0.15), ncol=3, frameon=False)
        ax.axvline(0, color=INK, lw=0.9, zorder=2)
        ax.invert_yaxis()
        _style(ax, xlabel="contrast, unconstrained space")
        ax.set_title(title, color=INK)
    fig.suptitle("The group difference lives in the accumulator SNR $vB$, not in $v$ or $B$ "
                 "alone — and not in the RT-driving ratio $B/v$", color=INK, fontsize=11)
    fig.tight_layout()
    _save(fig, "fig_derived_contrasts")


def fig_power() -> None:
    t = pd.read_csv(os.path.join(IN, "contrast_power.csv"))
    order = ["a0", "v", "B", "tau", "w_corr", "w_err", "p_lapse"]
    keys = [("marmoset", "Shank3"), ("human", "ASD"), ("human", "PMS")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (sp, grp) in zip(axes, keys):
        sub = t[(t.species == sp) & (t.group == grp)].set_index("param")
        for pi, p in enumerate(order):
            if p not in sub.index:
                continue
            r = sub.loc[p]
            sb = r.sigma_between_ref
            mde = r.mde95 / sb
            obs = abs(r.observed_contrast) / sb
            ax.barh(pi, mde, color=GRID, edgecolor=INK_MUTED, lw=0.6, height=0.62,
                    zorder=2, label="_")
            ax.plot([obs], [pi], marker="o", ms=6.4, zorder=4,
                    color=SERIES[1] if obs > mde else SERIES[0],
                    mfc=SERIES[1] if obs > mde else SURFACE,
                    mec=SERIES[1] if obs > mde else SERIES[0])
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([PARAM_LABEL[p] for p in order] if ax is axes[0]
                           else [""] * len(order))
        ax.invert_yaxis()
        _style(ax, xlabel="effect size, in between-unit SDs")
        ax.set_title(f"{sp}  {grp}  (n = {int(sub.n_subjects_grp.iloc[0])} vs "
                     f"{int(sub.n_subjects_ref.iloc[0])})", color=INK)
    axes[0].legend(handles=[
        Line2D([], [], color=GRID, lw=8, label="minimum detectable effect (95%)"),
        Line2D([], [], color=SERIES[1], marker="o", lw=0, label="observed, detected"),
        Line2D([], [], color=SERIES[0], marker="o", lw=0, mfc=SURFACE,
               label="observed, below detection")],
        loc="upper center", bbox_to_anchor=(1.75, -0.16), ncol=3, frameon=False)
    fig.suptitle("What this design could have detected: minimum detectable contrast "
                 "vs the contrast actually observed", color=INK, fontsize=11)
    fig.tight_layout()
    _save(fig, "fig_power")


def main() -> None:
    fig_unit_of_analysis()
    fig_derived_contrasts()
    fig_power()
    fig_ppc_group_delta()


if __name__ == "__main__":
    main()
