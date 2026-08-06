#!/usr/bin/env python
"""Compare the engaged-sessions-only marmoset refit against the all-sessions fit.

Answers the collaborator's question directly: for each parameter (w_err first),
does the WT vs Shank3 difference survive when only engaged sessions are used?

The baseline defaults to group_outputs_ar_120k_anylen, which used the SAME model,
seed, and pooling rule (MIN_TRIALS=1, MIN_POOLED=64) as the engaged run — so the
only thing that differs between the two tables is the engagement filter itself.

Outputs (in ENGAGED_DIR)
-----------------------
  engaged_vs_all_per_stage.csv   per (param, stage): both groups' means, both
                                 effect sizes, both p-values, and whether the
                                 effect survives
  engaged_vs_all_summary.csv     one row per param x stage for w_err et al.,
                                 wide format for pasting into email/thesis
  engaged_vs_all_paired.csv      within-animal paired shift (engaged - all) per
                                 param x stage x group
  engaged_vs_all_<param>.png     per-parameter figure: all-sessions vs engaged,
                                 per stage, both groups
  engaged_vs_all_report.md       human-readable writeup

Usage
-----
    ENGAGED_DIR=group_outputs_engaged \
    BASELINE_DIR=group_outputs_ar_120k_anylen \
        python scripts/compare_engaged_vs_all.py
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ENGAGED_DIR  = os.environ.get("ENGAGED_DIR", "group_outputs_engaged")
BASELINE_DIR = os.environ.get("BASELINE_DIR", "group_outputs_ar_120k_anylen")
CELLS_CSV    = os.environ.get("CELLS_CSV", "all_animals_all_stages.csv")
ALPHA        = float(os.environ.get("ALPHA", "0.05"))
# Stages reported as primary. 60-40 is excluded by default: the flat 62% accuracy
# bar is miscalibrated there against a task ceiling of ~60%, so its "disengaged"
# sessions are not true disengagement.
STAGES = [s.strip() for s in os.environ.get(
    "STAGES", "100-0,90-10,80-20,70-30,randomProb").split(",") if s.strip()]
FLAGGED_STAGES = [s.strip() for s in os.environ.get(
    "FLAGGED_STAGES", "60-40").split(",") if s.strip()]
PARAMS_ENV = os.environ.get("PARAMS", "").strip()
# w_err first — it is the parameter the collaborator asked about.
PARAM_ORDER = ["w_err", "w_corr", "v", "B", "a0", "tau", "p_lapse", "lam"]


def _params_in(df: pd.DataFrame) -> list[str]:
    if PARAMS_ENV:
        return [p.strip() for p in PARAMS_ENV.split(",") if p.strip()]
    present = [p for p in PARAM_ORDER if p in df.columns and f"{p}_sd" in df.columns]
    if not present:
        raise RuntimeError(f"No known parameter columns found in {list(df.columns)}")
    return present


def _group_test(sk: np.ndarray, wt: np.ndarray) -> dict:
    """Welch t + Mann-Whitney + Cohen's d for Shank3 vs WT, sign = Shank3 - WT."""
    if len(wt) < 2 or len(sk) < 2:
        return dict(n_wt=len(wt), n_shank3=len(sk), mean_wt=np.nan, mean_shank3=np.nan,
                    diff=np.nan, t_p=np.nan, mwu_p=np.nan, cohens_d=np.nan)
    pooled_sd = math.sqrt(((len(wt) - 1) * wt.var(ddof=1)
                          + (len(sk) - 1) * sk.var(ddof=1))
                          / max(1, len(wt) + len(sk) - 2))
    return dict(
        n_wt=len(wt), n_shank3=len(sk),
        mean_wt=float(wt.mean()), mean_shank3=float(sk.mean()),
        diff=float(sk.mean() - wt.mean()),
        t_p=float(stats.ttest_ind(sk, wt, equal_var=False, nan_policy="omit").pvalue),
        mwu_p=float(stats.mannwhitneyu(sk, wt, alternative="two-sided").pvalue),
        cohens_d=float((sk.mean() - wt.mean()) / pooled_sd) if pooled_sd > 0 else np.nan,
    )


def match_cells(base: pd.DataFrame, eng: pd.DataFrame) -> pd.DataFrame:
    """Restrict the all-sessions table to the (animal, stage) cells the engaged
    refit actually produced, so the two arms cover the same animals."""
    eng_cells = set(map(tuple, eng[["animal", "stage"]].values))
    keep = [(a, s) in eng_cells for a, s in base[["animal", "stage"]].values]
    return base[keep].copy()


def _verdict(p_ref: float, p_eng: float, d_ref: float, d_eng: float) -> tuple[bool, str]:
    sig_ref, sig_eng = p_ref < ALPHA, p_eng < ALPHA
    same_sign = np.sign(d_ref) == np.sign(d_eng)
    survives = bool(sig_ref and sig_eng and same_sign)
    return survives, (
        "survives"     if survives else
        "sign flipped" if sig_ref and sig_eng else
        "lost"         if sig_ref and not sig_eng else
        "newly sig"    if sig_eng and not sig_ref else
        "ns in both"
    )


def per_stage_comparison(eng: pd.DataFrame, base: pd.DataFrame,
                         params: list[str], stages: list[str]) -> pd.DataFrame:
    """Three arms per (param, stage):

      all          every cell in the all-sessions baseline (the published number)
      all_matched  baseline restricted to the cells the engaged run actually fit
      engaged      engaged-sessions-only refit

    `verdict` compares engaged against `all_matched`, so a lost effect is
    attributable to the engagement filter rather than to animals dropping out of
    the table when they have too few engaged trials. `verdict_vs_all` compares
    against the full baseline for reference.
    """
    base_matched = match_cells(base, eng)

    rows = []
    for param in params:
        for stage in stages:
            row = dict(param=param, stage=stage,
                       primary=stage not in FLAGGED_STAGES)
            for tag, df in (("all", base), ("all_matched", base_matched),
                            ("engaged", eng)):
                sub = df[df["stage"] == stage]
                res = _group_test(
                    sub.loc[sub["group"] == "Shank3", param].dropna().values,
                    sub.loc[sub["group"] == "WT", param].dropna().values,
                )
                row.update({f"{k}_{tag}": v for k, v in res.items()})

            row["survives"], row["verdict"] = _verdict(
                row["t_p_all_matched"], row["t_p_engaged"],
                row["diff_all_matched"], row["diff_engaged"])
            _, row["verdict_vs_all"] = _verdict(
                row["t_p_all"], row["t_p_engaged"],
                row["diff_all"], row["diff_engaged"])

            d_ref = row["cohens_d_all_matched"]
            row["d_shrinkage"] = (
                1.0 - abs(row["cohens_d_engaged"]) / abs(d_ref)
                if np.isfinite(d_ref) and d_ref != 0 else np.nan
            )
            rows.append(row)
    return pd.DataFrame(rows)


def paired_shift(eng: pd.DataFrame, base: pd.DataFrame,
                 params: list[str], stages: list[str]) -> pd.DataFrame:
    """Within-animal engaged-minus-all shift, per param x stage x group.

    This isolates what the engagement filter did to each animal's estimate,
    independent of which animals happen to be in each table.
    """
    key = ["animal", "group", "stage"]
    rows = []
    for param in params:
        m = base[key + [param]].merge(
            eng[key + [param]], on=key, how="inner", suffixes=("_all", "_engaged"))
        m = m[m["stage"].isin(stages)]
        for (stage, group), g in m.groupby(["stage", "group"]):
            delta = (g[f"{param}_engaged"] - g[f"{param}_all"]).dropna().values
            row = dict(param=param, stage=stage, group=group, n_animals=len(delta),
                       mean_shift=float(delta.mean()) if len(delta) else np.nan,
                       median_shift=float(np.median(delta)) if len(delta) else np.nan)
            if len(delta) >= 2:
                row["wilcoxon_p"] = float(
                    stats.wilcoxon(delta).pvalue) if np.any(delta != 0) else 1.0
                row["paired_t_p"] = float(stats.ttest_rel(
                    g[f"{param}_engaged"], g[f"{param}_all"], nan_policy="omit").pvalue)
            else:
                row["wilcoxon_p"] = np.nan
                row["paired_t_p"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def plot_param(eng: pd.DataFrame, base: pd.DataFrame, param: str,
               stages: list[str], comp: pd.DataFrame, outpath: str) -> None:
    """Two panels: all-sessions and engaged-only, group means +/- SEM per stage,
    plus per-animal points, so shrink-vs-survive is visible at a glance."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    colors = {"WT": "steelblue", "Shank3": "tomato"}
    rng = np.random.default_rng(0)
    x_pos = {s: i for i, s in enumerate(stages)}

    arms = (("all sessions (cell-matched)", match_cells(base, eng), "t_p_all_matched"),
            ("engaged sessions only", eng, "t_p_engaged"))
    for ax, (tag, df, p_key) in zip(axes, arms):
        for g, c in colors.items():
            xs, ys, sems = [], [], []
            for s in stages:
                vals = df.loc[(df["group"] == g) & (df["stage"] == s),
                              param].dropna().values
                if not len(vals):
                    continue
                jitter = (rng.random(len(vals)) - 0.5) * 0.18
                off = -0.12 if g == "WT" else 0.12
                ax.scatter(x_pos[s] + off + jitter, vals, s=14, color=c,
                           alpha=0.45, edgecolors="none", zorder=2)
                xs.append(x_pos[s] + off)
                ys.append(vals.mean())
                sems.append(vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
            ax.errorbar(xs, ys, yerr=sems, marker="o", color=c, label=g,
                        capsize=3, lw=2, zorder=3, markeredgecolor="black")
        for s in stages:
            r = comp[(comp["param"] == param) & (comp["stage"] == s)]
            if not len(r):
                continue
            p = r.iloc[0][p_key]
            if np.isfinite(p):
                star = ("***" if p < 1e-3 else "**" if p < 1e-2
                        else "*" if p < ALPHA else "n.s.")
                ax.annotate(star, (x_pos[s], 1.0), xycoords=("data", "axes fraction"),
                            ha="center", va="bottom", fontsize=9,
                            annotation_clip=False)
        ax.set_xticks(list(x_pos.values()))
        ax.set_xticklabels(stages, rotation=30, fontsize=9)
        ax.set_title(tag)
        ax.set_ylabel(param)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=9, loc="best")
    fig.suptitle(f"{param}: all sessions vs engaged sessions only, same animals "
                 f"in both panels (Shank3 vs WT, mean ± SEM, per-animal points)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_report(comp: pd.DataFrame, paired: pd.DataFrame, params: list[str],
                 counts: dict, outpath: str,
                 exposure: pd.DataFrame | None = None) -> None:
    L = ["# Engaged-sessions-only refit vs all-sessions fit", ""]
    L.append(f"- Engaged fits: `{ENGAGED_DIR}`  |  all-sessions baseline: "
             f"`{BASELINE_DIR}` (same model, seed, and pooling rule)")
    L.append(f"- Effect sign convention: **positive = Shank3 > WT**. "
             f"Significance at alpha = {ALPHA} (Welch t on per-animal "
             f"posterior means).")
    L.append(f"- Primary stages: {', '.join(STAGES)}. "
             f"Flagged/excluded: {', '.join(FLAGGED_STAGES) or 'none'} "
             f"(flat 62% bar is miscalibrated against the ~60% ceiling there).")
    if counts:
        L.append(f"- Cells: {counts.get('n_engaged_cells')} engaged vs "
                 f"{counts.get('n_baseline_cells')} all-sessions; "
                 f"animals {counts.get('n_engaged_animals')} vs "
                 f"{counts.get('n_baseline_animals')}.")
    L.append("")

    if exposure is not None and len(exposure):
        L.append("## Engaged-session exposure")
        L.append("")
        L.append("| stage | group | sessions | engaged | % engaged |")
        L.append("|---|---|---|---|---|")
        for _, r in exposure.iterrows():
            L.append(f"| {r['stage']} | {r['group']} | {int(r['n_sessions'])} "
                     f"| {int(r['n_engaged'])} | {100 * r['frac_engaged']:.1f}% |")
        L.append("")

    for param in params:
        sub = comp[(comp["param"] == param) & comp["primary"]]
        if not len(sub):
            continue
        n_surv = int(sub["survives"].sum())
        n_sig_matched = int((sub["t_p_all_matched"] < ALPHA).sum())
        L.append(f"## {param}")
        L.append("")
        L.append(f"Significant in {n_sig_matched}/{len(sub)} primary stages on the "
                 f"cell-matched all-sessions fit; **{n_surv}/{len(sub)} survive** "
                 f"the engaged-only refit.")
        L.append("")
        L.append("| stage | all sessions | all, cell-matched | engaged only "
                 "| verdict | n engaged (WT/Shank3) |")
        L.append("|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            L.append(
                f"| {r['stage']} "
                f"| {r['diff_all']:+.3f} (d={r['cohens_d_all']:+.2f}, "
                f"p={r['t_p_all']:.3g}) "
                f"| {r['diff_all_matched']:+.3f} "
                f"(d={r['cohens_d_all_matched']:+.2f}, "
                f"p={r['t_p_all_matched']:.3g}) "
                f"| {r['diff_engaged']:+.3f} (d={r['cohens_d_engaged']:+.2f}, "
                f"p={r['t_p_engaged']:.3g}) "
                f"| {r['verdict']} "
                f"| {int(r['n_wt_engaged'])}/{int(r['n_shank3_engaged'])} |"
            )
        L.append("")
        L.append("Columns are the Shank3−WT difference in posterior means "
                 "(positive = Shank3 higher). *all sessions* is every fitted cell; "
                 "*all, cell-matched* restricts it to the cells the engaged refit "
                 "also fit; the verdict compares *engaged only* against that "
                 "matched column.")
        L.append("")
        ps = paired[(paired["param"] == param) & paired["stage"].isin(STAGES)]
        if len(ps):
            L.append("Within-animal shift from dropping disengaged sessions "
                     "(engaged − all):")
            L.append("")
            L.append("| stage | group | n | mean shift | Wilcoxon p |")
            L.append("|---|---|---|---|---|")
            for _, r in ps.sort_values(["stage", "group"]).iterrows():
                L.append(f"| {r['stage']} | {r['group']} | {int(r['n_animals'])} "
                         f"| {r['mean_shift']:+.4f} | {r['wilcoxon_p']:.3g} |")
            L.append("")

    flagged = comp[~comp["primary"]]
    if len(flagged):
        L.append("## Flagged stages (interpret with care)")
        L.append("")
        L.append("| param | stage | all p | matched p | engaged p "
                 "| engaged n (WT/Shank3) |")
        L.append("|---|---|---|---|---|---|")
        for _, r in flagged.iterrows():
            L.append(f"| {r['param']} | {r['stage']} | {r['t_p_all']:.3g} "
                     f"| {r['t_p_all_matched']:.3g} | {r['t_p_engaged']:.3g} "
                     f"| {int(r['n_wt_engaged'])}/{int(r['n_shank3_engaged'])} |")
        L.append("")

    with open(outpath, "w") as f:
        f.write("\n".join(L) + "\n")


def _engagement_csv_path() -> str | None:
    """ENGAGEMENT_CSV if set, else whatever the engaged run recorded in its manifest."""
    p = os.environ.get("ENGAGEMENT_CSV", "").strip()
    if not p:
        mpath = os.path.join(ENGAGED_DIR, "manifest.json")
        if os.path.exists(mpath):
            with open(mpath) as f:
                p = json.load(f).get("engagement_csv") or ""
    if p and not os.path.exists(p):
        print(f"[warn] engagement labels not found at {p}; "
              f"skipping the exposure table")
        return None
    return p or None


def engagement_summary(csv_path: str) -> pd.DataFrame:
    """Fraction of sessions labelled engaged, per stage x genotype.

    Reported so the group stats sit next to the exposure they are conditioned on:
    if one genotype loses far more sessions, that is what the refit is correcting
    for. Genotype here is the engagement CSV's own label, uppercased to match the
    trial data's "Shank3".
    """
    e = pd.read_csv(csv_path)
    if e["engaged"].dtype == object:
        e["engaged"] = e["engaged"].astype(str).str.strip().str.lower().isin(
            {"true", "1", "yes", "t"})
    e["group"] = e["group"].replace({"SHANK3": "Shank3"})
    g = (e.groupby(["stage", "group"])
          .agg(n_sessions=("engaged", "size"),
               n_engaged=("engaged", "sum"),
               frac_engaged=("engaged", "mean"),
               n_animals=("name", "nunique"))
          .reset_index())
    g["frac_engaged"] = g["frac_engaged"].round(4)
    return g


def main() -> None:
    eng_csv  = os.path.join(ENGAGED_DIR, CELLS_CSV)
    base_csv = os.path.join(BASELINE_DIR, CELLS_CSV)
    for p in (eng_csv, base_csv):
        if not os.path.exists(p):
            raise SystemExit(f"Missing per-cell table: {p}")
    eng  = pd.read_csv(eng_csv)
    base = pd.read_csv(base_csv)

    params = _params_in(eng)
    missing = [p for p in params if p not in base.columns]
    if missing:
        raise SystemExit(
            f"Baseline {base_csv} lacks parameters {missing} — the two runs used "
            f"different models and are not comparable."
        )
    all_stages = STAGES + [s for s in FLAGGED_STAGES
                           if s in set(eng["stage"]) | set(base["stage"])]

    print(f"Comparing {len(eng)} engaged cells vs {len(base)} all-sessions cells")
    print(f"  params: {params}")
    print(f"  primary stages: {STAGES}  flagged: {FLAGGED_STAGES}")

    comp = per_stage_comparison(eng, base, params, all_stages)
    comp.to_csv(os.path.join(ENGAGED_DIR, "engaged_vs_all_per_stage.csv"), index=False)

    summary_cols = ["param", "stage", "primary",
                    "n_wt_all", "n_shank3_all", "diff_all", "cohens_d_all", "t_p_all",
                    "n_wt_all_matched", "n_shank3_all_matched", "diff_all_matched",
                    "cohens_d_all_matched", "t_p_all_matched",
                    "n_wt_engaged", "n_shank3_engaged",
                    "mean_wt_engaged", "mean_shank3_engaged", "diff_engaged",
                    "cohens_d_engaged", "t_p_engaged", "mwu_p_engaged",
                    "d_shrinkage", "survives", "verdict", "verdict_vs_all"]
    comp[[c for c in summary_cols if c in comp.columns]].to_csv(
        os.path.join(ENGAGED_DIR, "engaged_vs_all_summary.csv"), index=False)

    paired = paired_shift(eng, base, params, all_stages)
    paired.to_csv(os.path.join(ENGAGED_DIR, "engaged_vs_all_paired.csv"), index=False)

    exposure = None
    eng_csv_path = _engagement_csv_path()
    if eng_csv_path:
        exposure = engagement_summary(eng_csv_path)
        exposure.to_csv(os.path.join(ENGAGED_DIR, "engagement_summary.csv"),
                        index=False)
        print("\n=== Engaged-session fraction per stage x group ===")
        print(exposure.to_string(index=False))

    for param in params:
        plot_param(eng, base, param, STAGES, comp,
                   os.path.join(ENGAGED_DIR, f"engaged_vs_all_{param}.png"))

    counts = dict(
        n_engaged_cells=int(len(eng)), n_baseline_cells=int(len(base)),
        n_engaged_animals=int(eng["animal"].nunique()),
        n_baseline_animals=int(base["animal"].nunique()),
    )
    write_report(comp, paired, params, counts,
                 os.path.join(ENGAGED_DIR, "engaged_vs_all_report.md"),
                 exposure=exposure)
    with open(os.path.join(ENGAGED_DIR, "engaged_vs_all_counts.json"), "w") as f:
        json.dump(counts, f, indent=2)

    print("\n=== w_err, primary stages ===")
    w = comp[(comp["param"] == "w_err") & comp["primary"]]
    if len(w):
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(w[["stage", "diff_all", "t_p_all",
                     "diff_all_matched", "cohens_d_all_matched", "t_p_all_matched",
                     "diff_engaged", "cohens_d_engaged", "t_p_engaged",
                     "verdict"]].to_string(index=False,
                                           float_format=lambda v: f"{v:.4g}"))
    print(f"\nWrote engaged_vs_all_* outputs to {ENGAGED_DIR}")


if __name__ == "__main__":
    main()
