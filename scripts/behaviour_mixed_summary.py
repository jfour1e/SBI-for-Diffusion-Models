"""Compare the behavioural mixed models with aggregated t-tests and stage-2 parameters.

Reads the CSVs written by scripts/behaviour_mixed_{human,marmoset,perm}.R and writes
verdict_{marmoset,human,dispersion}.csv plus two figures to OUTDIR.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/behaviour_mixed_summary.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

OUT = os.environ.get("OUTDIR", "hierarchical/behaviour_mixed_models")
STAGE2 = os.environ.get("STAGE2", "hierarchical/marmoset_v2ann2_student_t")
STAGES = ["100-0", "90-10", "80-20", "70-30", "60-40", "randomProb"]

# house palette (scripts/hierarchical_report.py)
SERIES = ["#2a78d6", "#eb6834"]
MARKERS = ["o", "^"]
SURFACE, INK, INK_2, INK_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8983", "#e3e2dd"
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8.5, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": INK_2, "axes.linewidth": 0.8,
})


def _style(ax, *, xlabel=None, ylabel=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2)


def _pick(df, **eq):
    m = np.ones(len(df), bool)
    for k, v in eq.items():
        m &= (df[k] == v).to_numpy()
    return df[m]


def _ci(row):
    """emmeans writes t-based CIs as lower.CL/upper.CL and z-based as asymp.*CL."""
    for lo, hi in [("lower.CL", "upper.CL"), ("asymp.LCL", "asymp.UCL")]:
        if lo in row and pd.notna(row.get(lo)):
            return float(row[lo]), float(row[hi])
    return np.nan, np.nan


def _stars(p):
    if not np.isfinite(p):
        return "n/a"
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


def agg_logit_tests() -> pd.DataFrame:
    """Per-stage Welch t-tests on the empirical logit log((k+.5)/(n-k+.5)) of accuracy."""
    from scipy import stats
    d = pd.read_csv(f"{OUT}/trials_marmoset.csv.gz",
                    usecols=["animal", "group", "stage", "session", "correct"])
    ses = d.groupby(["session", "animal", "group", "stage"], as_index=False).correct.agg(
        ["sum", "size"])
    ses = ses.rename(columns={"sum": "k", "size": "n"})
    ses["elogit"] = np.log((ses.k + 0.5) / (ses.n - ses.k + 0.5))
    rows = []
    for stg in STAGES + ["POOLED"]:
        z = ses if stg == "POOLED" else ses[ses.stage == stg]
        for level, unit in [("session mean", z),
                            ("animal mean",
                             z.groupby(["animal", "group"], as_index=False).elogit.mean())]:
            a = unit.loc[unit.group == "Shank3", "elogit"].to_numpy(float)
            b = unit.loc[unit.group == "WT", "elogit"].to_numpy(float)
            if len(a) < 2 or len(b) < 2:
                continue
            tt = stats.ttest_ind(a, b, equal_var=False)
            ci = tt.confidence_interval()
            rows.append(dict(stage=stg, statistic_name="logit_accuracy", level=level,
                             delta=a.mean() - b.mean(), ci_lo=ci.low, ci_hi=ci.high,
                             t=tt.statistic, df=tt.df, p=tt.pvalue,
                             method="Welch t-test on unweighted unit means of the "
                                    "empirical logit (the WEAK test, GLMM scale)"))
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/marmoset_aggregated_logit_ttests.csv", index=False)
    return out


# ---------------------------------------------------------------- marmoset
def marmoset_verdict() -> pd.DataFrame:
    ctr = pd.read_csv(f"{OUT}/marmoset_contrasts.csv")
    agg = pd.concat([pd.read_csv(f"{OUT}/marmoset_aggregated_ttests.csv"),
                     agg_logit_tests()], ignore_index=True)
    perm_f = f"{OUT}/marmoset_perm_per_stage_studentised.csv"
    if not os.path.exists(perm_f):
        perm_f = f"{OUT}/marmoset_perm_per_stage.csv"
    perm = pd.read_csv(perm_f) if os.path.exists(perm_f) else None
    omni_f = f"{OUT}/marmoset_perm_omnibus.csv"
    omni = pd.read_csv(omni_f) if os.path.exists(omni_f) else None

    rows = []
    spec = [("accuracy (logit)", "M-ACC", "logit", "logit_accuracy"),
            ("log RT", "M-RT", "log_rt", "mean_log_rt")]
    for label, model, scale, aggstat in spec:
        c = _pick(ctr, model=model, scale=scale)
        for stg in STAGES + ["POOLED (unweighted mean)"]:
            cs = c[c.stage == stg]
            if not len(cs):
                continue
            r = cs.iloc[0]
            lo, hi = _ci(r)
            stat = r.get("t.ratio") if pd.notna(r.get("t.ratio")) else r.get("z.ratio")
            aggstg = "POOLED" if stg.startswith("POOLED") else stg
            a_s = _pick(agg, stage=aggstg, statistic_name=aggstat, level="session mean")
            a_a = _pick(agg, stage=aggstg, statistic_name=aggstat, level="animal mean")
            out = dict(
                outcome=label, stage=stg,
                mm_estimate=float(r["estimate"]), mm_se=float(r["SE"]),
                mm_ci_lo=lo, mm_ci_hi=hi, mm_stat=float(stat) if pd.notna(stat) else np.nan,
                mm_df=float(r["df"]) if pd.notna(r.get("df")) else np.nan,
                mm_p=float(r["p.value"]),
                agg_animal_ci_lo=float(a_a.ci_lo.iloc[0]) if len(a_a) else np.nan,
                agg_animal_ci_hi=float(a_a.ci_hi.iloc[0]) if len(a_a) else np.nan,
                agg_session_delta=float(a_s.delta.iloc[0]) if len(a_s) else np.nan,
                agg_session_p=float(a_s.p.iloc[0]) if len(a_s) else np.nan,
                agg_animal_delta=float(a_a.delta.iloc[0]) if len(a_a) else np.nan,
                agg_animal_p=float(a_a.p.iloc[0]) if len(a_a) else np.nan,
            )
            if perm is not None:
                po = "accuracy (logit)" if label.startswith("accuracy") else "log RT"
                ps = _pick(perm, outcome=po, stage=stg)
                out["perm_p"] = float(ps.p_perm_uncorrected.iloc[0]) if len(ps) else np.nan
                col = ("p_perm_maxT_studentised" if "p_perm_maxT_studentised" in ps
                       else "p_perm_maxT_corrected")
                out["perm_p_maxT"] = float(ps[col].iloc[0]) if len(ps) else np.nan
                out["perm_null_sd_of_t"] = (float(ps.null_sd_of_t.iloc[0])
                                            if len(ps) and "null_sd_of_t" in ps else np.nan)
            if omni is not None and stg.startswith("POOLED"):
                key = "RT" if label == "log RT" else "ACC"
                om = omni[omni.statistic.str.startswith(key + ":")]
                if len(om):
                    out["perm_p_interaction_omnibus"] = float(om.p_perm.iloc[0])
                    out["asymptotic_p_interaction_omnibus"] = float(om.p_asymptotic.iloc[0])
            rows.append(out)

    d = pd.DataFrame(rows)
    d["mm_sig"] = d.mm_p < 0.05
    d["agg_animal_sig"] = d.agg_animal_p < 0.05
    d["agg_session_sig"] = d.agg_session_p < 0.05
    d["verdict_asymptotic"] = np.where(
        d.mm_sig & ~d.agg_animal_sig, "MIXED MODEL FINDS IT, aggregation misses it",
        np.where(~d.mm_sig & d.agg_animal_sig, "aggregation claims it, mixed model does not",
                 np.where(d.mm_sig, "AGREE: both significant", "AGREE: both null")))
    if "perm_p_maxT" in d:
        pm = d.perm_p_maxT
        d["verdict_permutation"] = np.where(
            pm.isna(), "no permutation analogue (see omnibus columns)",
            np.where(pm < 0.05, "REAL: survives family-wise permutation correction",
                     np.where(d.perm_p < 0.05,
                              "nominal only: permutation p<.05 but not family-wise",
                              "null under permutation")))
    return d


def dispersion_verdict() -> pd.DataFrame:
    """Behavioural variance-component ratios beside stage-2 within-animal SD ratios."""
    beh = pd.read_csv(f"{OUT}/dispersion_ratios.csv")
    beh = beh[(beh.species == "marmoset") & (beh.group == "Shank3")].copy()
    beh["outcome"] = np.where(beh.model.str.contains("RT"), "log RT", "accuracy (logit)")
    beh["component"] = beh.outcome + "  |  " + beh.component
    beh["source"] = "behaviour, variance component (Shank3/WT)"
    beh["level"] = np.nan

    par = pd.read_csv(f"{STAGE2}/variability_contrasts.csv")
    par = par[par.quantity == "log_sigma_within_ratio"].copy()
    par["source"] = "stage-2 parameter, within-animal SD (Shank3/WT)"
    par["component"] = par.param
    par["ratio"] = par.fold_change
    par["ratio_lo95"] = np.exp(par.lo95)
    par["ratio_hi95"] = np.exp(par.hi95)
    par["log_ratio"] = par["median"]
    par["log_ratio_se"] = np.nan
    par["p_wald"] = np.nan
    par["level"] = np.nan
    par["sd_reference"] = par.sigma_ref if "sigma_ref" in par else np.nan
    par["sd_group"] = par.sigma_group if "sigma_group" in par else np.nan

    keep = ["source", "component", "level", "ratio", "ratio_lo95", "ratio_hi95",
            "log_ratio", "log_ratio_se", "p_wald", "sd_reference", "sd_group"]
    for c in keep:
        for df in (beh, par):
            if c not in df:
                df[c] = np.nan
    return pd.concat([beh[keep], par[keep]], ignore_index=True)


def human_verdict() -> pd.DataFrame:
    ctr = pd.read_csv(f"{OUT}/human_contrasts.csv")
    agg = pd.read_csv(f"{OUT}/human_aggregated_ttests.csv")
    rows = []
    for scale, aggstat, label in [("logit(accuracy)", "accuracy", "accuracy (logit)"),
                                  ("log_rt (Satterthwaite)", "mean_log_rt", "log RT")]:
        for g in ["ASD", "PMS"]:
            cs = ctr[(ctr.scale == scale) & (ctr.contrast == f"{g} - TD")]
            a = _pick(agg, statistic_name=aggstat, group=g)
            if not len(cs):
                continue
            r = cs.iloc[0]
            lo, hi = _ci(r)
            stat = r.get("t.ratio") if pd.notna(r.get("t.ratio")) else r.get("z.ratio")
            rows.append(dict(
                outcome=label, group=g, mm_estimate=float(r["estimate"]),
                mm_se=float(r["SE"]), mm_ci_lo=lo, mm_ci_hi=hi,
                mm_stat=float(stat) if pd.notna(stat) else np.nan,
                mm_df=float(r["df"]) if pd.notna(r.get("df")) else np.nan,
                mm_p=float(r["p.value"]),
                agg_subject_delta=float(a.delta.iloc[0]) if len(a) else np.nan,
                agg_subject_p=float(a.p.iloc[0]) if len(a) else np.nan))
    d = pd.DataFrame(rows)
    d["verdict"] = np.where(
        (d.mm_p < 0.05) & (d.agg_subject_p >= 0.05),
        "MIXED MODEL FINDS IT, aggregation misses it",
        np.where((d.mm_p >= 0.05) & (d.agg_subject_p < 0.05),
                 "aggregation claims it, mixed model does not",
                 np.where(d.mm_p < 0.05, "AGREE: both significant", "AGREE: both null")))
    return d


# ---------------------------------------------------------------- figures
def fig_per_stage(v: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.0))
    x = np.arange(len(STAGES))
    for ax, outcome, ylab in zip(
            axes, ["accuracy (logit)", "log RT"],
            ["Shank3 - WT, accuracy (log-odds)", "Shank3 - WT, log RT"]):
        d = v[(v.outcome == outcome) & (v.stage.isin(STAGES))].set_index("stage").loc[STAGES]
        for xi, (_, r) in zip(x - 0.13, d.iterrows()):
            ax.plot([xi, xi], [r.mm_ci_lo, r.mm_ci_hi], color=SERIES[0], lw=1.9,
                    solid_capstyle="round", zorder=5)
            ax.plot([xi], [r.mm_estimate], MARKERS[0], ms=6.8, color=SERIES[0],
                    mfc=SERIES[0] if r.mm_sig else SURFACE, mew=1.7, zorder=6)
        for xi, (_, r) in zip(x + 0.13, d.iterrows()):
            ax.plot([xi, xi], [r.agg_animal_ci_lo, r.agg_animal_ci_hi], color=SERIES[1],
                    lw=1.9, solid_capstyle="round", zorder=5)
            ax.plot([xi], [r.agg_animal_delta], MARKERS[1], ms=6.8, color=SERIES[1],
                    mfc=SERIES[1] if r.agg_animal_sig else SURFACE, mew=1.7, zorder=6)
        pooled = v[(v.outcome == outcome) & (v.stage.str.startswith("POOLED"))]
        if len(pooled):
            pv = float(pooled.mm_estimate.iloc[0])
            ax.axhline(pv, color=INK_MUTED, lw=1.1, ls=(0, (5, 3)), zorder=2)
            ax.text(0.015, 0.025, "dashed: stage-pooled mixed-model mean = %.3f "
                    "(p = %.2f)" % (pv, float(pooled.mm_p.iloc[0])),
                    transform=ax.transAxes, fontsize=7.3, color=INK_MUTED,
                    va="bottom", ha="left")
        ax.axhline(0, color=INK, lw=0.9, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(STAGES, rotation=30, ha="right")
        _style(ax, xlabel="stage (easy $\\rightarrow$ hard)", ylabel=ylab)
        ax.set_title("Accuracy" if outcome.startswith("accuracy") else "Log RT",
                     loc="left", color=INK, fontweight="bold")
        ax.set_xlim(-0.5, len(STAGES) - 0.5)
    fig.legend(handles=[
        Line2D([], [], color=SERIES[0], marker=MARKERS[0], lw=1.9, ms=6.8,
               label="GLMM / LMM, trial level, (1|animal) + (1|animal:session)"),
        Line2D([], [], color=SERIES[1], marker=MARKERS[1], lw=1.9, ms=6.8,
               label="Welch t-test on animal means (the weak test)"),
        Line2D([], [], color=INK_MUTED, marker="o", lw=0, ms=6.8, mfc=INK_MUTED,
               label="filled = p < 0.05"),
        Line2D([], [], color=INK_MUTED, marker="o", lw=0, ms=6.8, mfc=SURFACE,
               mew=1.7, label="open = n.s.")],
        loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Marmoset group differences per stage: the correct level of analysis "
                 "vs. aggregation", x=0.005, ha="left", color=INK, fontweight="bold")
    fig.text(0.005, 0.105, "Both series are on the same scale in each panel (accuracy as "
             "log-odds: the aggregated test uses the empirical logit). Note that the two "
             "point estimates nearly coincide -\naggregation does not bias the effect, it "
             "inflates the interval.", fontsize=7.2, color=INK_MUTED, va="top")
    fig.tight_layout(rect=(0, 0.15, 1, 0.95))
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{OUT}/fig_per_stage_verdict.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_dispersion(dv: pd.DataFrame) -> None:
    beh = dv[dv.source.str.startswith("behaviour")].copy()
    par = dv[dv.source.str.startswith("stage-2")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9),
                             gridspec_kw=dict(width_ratios=[1.15, 1]))
    for ax, d, title, color, mk in [
            (axes[0], beh, "A   Behavioural variance components", SERIES[0], MARKERS[0]),
            (axes[1], par, "B   Stage-2 parameter within-animal SD", SERIES[1], MARKERS[1])]:
        d = d.reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        ax.errorbar(d.ratio, y,
                    xerr=[np.maximum(d.ratio - d.ratio_lo95, 0),
                          np.maximum(d.ratio_hi95 - d.ratio, 0)],
                    fmt=mk, color=color, ms=6.5, lw=1.8, capsize=3, ls="none")
        for xi, yi, lo in zip(d.ratio, y, d.ratio_lo95):
            ax.plot([xi], [yi], mk, ms=6.5, color=color,
                    mfc=color if (np.isfinite(lo) and lo > 1) else SURFACE, mew=1.7)
        ax.axvline(1.0, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)))
        ax.set_yticks(y)
        lab = d.component.astype(str)
        ax.set_yticklabels(lab, color=INK, fontsize=8)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks([0.8, 1.0, 1.25, 1.6, 2.0])
        ax.set_xticklabels(["0.8", "1.0", "1.25", "1.6", "2.0"])
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.7, zorder=0); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("SD ratio  Shank3 / WT", color=INK_2)
        ax.set_title(title, loc="left", color=INK, fontweight="bold")
    fig.text(0.005, -0.02, "Filled = 95% interval excludes 1. Panel A is the behavioural "
             "location-scale mixed model (group-specific variance components); panel B is "
             "the stage-2 posterior.", fontsize=7.2, color=INK_MUTED, va="top")
    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{OUT}/fig_dispersion.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    v = marmoset_verdict()
    v.to_csv(f"{OUT}/verdict_marmoset.csv", index=False)
    h = human_verdict()
    h.to_csv(f"{OUT}/verdict_human.csv", index=False)
    dv = dispersion_verdict()
    dv.to_csv(f"{OUT}/verdict_dispersion.csv", index=False)
    fig_per_stage(v)
    fig_dispersion(dv)

    pd.set_option("display.width", 250)
    cols = ["outcome", "stage", "mm_estimate", "mm_ci_lo", "mm_ci_hi", "mm_p"]
    if "perm_p" in v:
        cols += ["perm_p", "perm_p_maxT"]
    cols += ["agg_animal_delta", "agg_animal_p"]
    cols += [c for c in ("verdict_asymptotic", "verdict_permutation") if c in v]
    print("=== MARMOSET ===");  print(v[cols].to_string(index=False))
    print("\n=== HUMAN ===");   print(h.to_string(index=False))
    print("\n=== DISPERSION ==="); print(dv.to_string(index=False))
    print("\nwrote verdict_{marmoset,human,dispersion}.csv, "
          "fig_per_stage_verdict.*, fig_dispersion.*")


if __name__ == "__main__":
    main()
