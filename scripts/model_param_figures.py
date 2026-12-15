#!/usr/bin/env python
"""Per-subject NPE parameter swarm figures and group tests, one species at a time.

Writes <out>/<species>_params.{png,svg,pdf} plus _tests.csv, _descriptives.csv,
_caption.txt and _manifest.json. p_lapse is not plotted.

Usage:
  .venv/bin/python scripts/model_param_figures.py --species marmoset \
      --csv group_outputs_marmoset_v2ann2/all_animals_all_stages.csv \
      --stage randomProb --out figures_model
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ---- palette / style ----
SURFACE = "#ffffff"
INK = "#000000"
AXIS = "#000000"
OKABE_ITO = {
    "gray": "#4d4d4d", "orange": "#e69f00", "blue": "#0072b2",
    "skyblue": "#56b4e9", "green": "#009e73", "vermillion": "#d55e00",
    "purple": "#cc79a7",
}
# Group colours are fixed per group (not per panel order), Okabe-Ito.
GROUP_COLOR = {
    "WT": OKABE_ITO["gray"],
    "TD": OKABE_ITO["gray"],
    "ASD": OKABE_ITO["orange"],
    "PMS": OKABE_ITO["blue"],
    "Shank3": OKABE_ITO["blue"],
    "SHANK3-HOM": OKABE_ITO["blue"],
    "SHANK3-HET": OKABE_ITO["skyblue"],
}
PANEL_LETTERS = "ABCDEF"

PARAMS = ["a0", "v", "B", "tau", "w_corr", "w_err"]
PARAM_LABEL = {
    "a0": "$a_0$ (fraction of $B$)",
    "v": "$v$ (per pulse)",
    "B": "$B$",
    "tau": r"$\tau$ (s)",
    "w_corr": "$w_{corr}$",
    "w_err": "$w_{err}$",
}
PARAM_TITLE = {
    "a0": "Starting point",
    "v": "Evidence per pulse",
    "B": "Decision boundary",
    "tau": "Non-decision time",
    "w_corr": "History bias, after correct",
    "w_err": "History bias, after error",
}

# species -> (group column order, display names, condition label)
SPECIES_GROUPS = {
    "marmoset": (["WT", "Shank3"], {"WT": "WT", "Shank3": "Shank3"}),
    "mouse": (["WT", "SHANK3-HET", "SHANK3-HOM"],
              {"WT": "WT", "SHANK3-HET": "HET", "SHANK3-HOM": "HOM"}),
    "human": (["TD", "ASD", "PMS"], {"TD": "TD", "ASD": "ASD", "PMS": "PMS"}),
}
SUBJECT_COL = {"marmoset": "animal", "mouse": "animal", "human": "subject"}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---- effect sizes ----
def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a>b) - P(a<b). Sign: positive means group `a` runs higher."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    diff = np.sign(a[:, None] - b[None, :])
    return float(diff.mean())


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Bias-corrected standardised mean difference (a - b), pooled SD."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if sp == 0:
        return np.nan
    d = (a.mean() - b.mean()) / sp
    return float(d * (1 - 3 / (4 * (n1 + n2) - 9)))


def rank_biserial(u: float, n1: int, n2: int) -> float:
    """Rank-biserial correlation from a Mann-Whitney U (group-1-vs-2 convention)."""
    return float(2.0 * u / (n1 * n2) - 1.0)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def stars(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


# ---- statistics ----
def _omnibus(samples, groups, family):
    """(test name, statistic, p, effect name, effect value) for one parameter."""
    if len(groups) == 2:
        a, b = samples
        if family == "parametric":
            t, p = stats.ttest_ind(a, b, equal_var=False)
            return "Welch t", float(t), float(p), "Hedges' g", hedges_g(a, b)
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        return ("Mann-Whitney U", float(u), float(p), "rank-biserial",
                rank_biserial(u, len(a), len(b)))
    if family == "parametric":
        res = stats.alexandergovern(*samples)
        # eta^2 from the ordinary one-way decomposition, descriptive only.
        allx = np.concatenate(samples)
        grand = allx.mean()
        ss_b = sum(len(x) * (x.mean() - grand) ** 2 for x in samples)
        ss_t = ((allx - grand) ** 2).sum()
        eta2 = float(ss_b / ss_t) if ss_t > 0 else np.nan
        return ("Alexander-Govern A", float(res.statistic), float(res.pvalue),
                "eta2", eta2)
    h, p = stats.kruskal(*samples)
    n = sum(len(x) for x in samples)
    return ("Kruskal-Wallis H", float(h), float(p), "eta2_H",
            float((h - len(groups) + 1) / (n - len(groups))))


def _posthoc(df, prm, groups, family):
    """Pairwise post-hoc rows."""
    sub = df[["group", prm]].dropna()
    if family == "parametric":
        import scikit_posthocs as sp
        tbl = sp.posthoc_games_howell(sub, val_col=prm, group_col="group")
        name, eff_name = "Games-Howell", "Hedges' g"
        eff = hedges_g
    else:
        import scikit_posthocs as sp
        tbl = sp.posthoc_dunn(sub, val_col=prm, group_col="group", p_adjust="holm")
        name, eff_name = "Dunn (Holm within param)", "Cliff's delta"
        eff = cliffs_delta
    rows = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            gi, gj = groups[i], groups[j]
            a = df.loc[df.group == gi, prm].dropna().to_numpy()
            b = df.loc[df.group == gj, prm].dropna().to_numpy()
            rows.append(dict(param=prm, test=name, comparison=f"{gi} vs {gj}",
                             statistic=np.nan, p_raw=float(tbl.loc[gi, gj]),
                             effect=eff_name, effect_size=eff(a, b),
                             n1=len(a), n2=len(b), role="posthoc"))
    return rows


def run_tests(df: pd.DataFrame, groups: list[str], family: str = "parametric",
              fdr: bool = False) -> pd.DataFrame:
    """Omnibus per parameter + pairwise post-hoc.

    The other family's omnibus p goes in `p_raw_other`. `fdr` applies
    Benjamini-Hochberg across the omnibus tests.
    """
    other = "nonparametric" if family == "parametric" else "parametric"
    rows = []
    for prm in PARAMS:
        samples = [df.loc[df.group == g, prm].dropna().to_numpy() for g in groups]
        name, statv, p, eff_name, eff_val = _omnibus(samples, groups, family)
        _, _, p_other, _, _ = _omnibus(samples, groups, other)
        rows.append(dict(param=prm, test=name, comparison="omnibus" if len(groups) > 2
                         else f"{groups[0]} vs {groups[1]}",
                         statistic=statv, p_raw=float(p), effect=eff_name,
                         effect_size=eff_val, n1=len(df), n2=np.nan,
                         role="omnibus", p_raw_other=float(p_other)))
        if len(groups) > 2:
            for r in _posthoc(df, prm, groups, family):
                rows.append(r)

    out = pd.DataFrame(rows)
    om = out.role == "omnibus"
    if fdr:
        out.loc[om, "p_fdr"] = bh_fdr(out.loc[om, "p_raw"].to_numpy())
        out["p_reported"] = out.p_fdr.where(om, out.p_raw)
    else:
        out["p_fdr"] = np.nan
        out["p_reported"] = out.p_raw
    out["signif"] = out.p_reported.map(stars)
    out["test_family"] = family
    out["fdr_applied"] = bool(fdr)
    return out


def hierarchical_tests(csv: str, stage: str, groups: list[str]) -> pd.DataFrame:
    """Build the tests frame from a stage-2 per_stage_contrasts.csv (95% CrI excludes zero)."""
    d = pd.read_csv(csv)
    d = d[d.stage == stage]
    if d.empty:
        raise SystemExit(f"{csv} has no rows for stage {stage!r}")
    rows = []
    for prm in PARAMS:
        r = d[d.param == prm]
        if r.empty:
            raise SystemExit(f"{csv} has no contrast for param {prm!r}")
        r = r.iloc[0]
        excl = bool(r["excludes_zero"])
        pdir = float(r["p_direction"])
        rows.append(dict(
            param=prm, test="stage-2 group contrast (95% CrI)",
            comparison=f"{groups[1]} vs {groups[0]}",
            statistic=float(r["median"]),
            p_raw=2.0 * (1.0 - pdir),      # two-sided probability of direction
            effect="contrast (log units)", effect_size=float(r["median"]),
            n1=np.nan, n2=np.nan, role="omnibus", p_raw_other=np.nan,
            lo95=float(r["lo95"]), hi95=float(r["hi95"]),
            p_direction=pdir, excludes_zero=excl,
        ))
    out = pd.DataFrame(rows)
    out["p_fdr"] = np.nan
    out["p_reported"] = out.p_raw
    out["signif"] = np.where(out.excludes_zero, "*", "n.s.")
    out["test_family"] = "hierarchical"
    out["fdr_applied"] = False
    return out


def descriptives(df: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows = []
    for prm in PARAMS:
        for g in groups:
            x = df.loc[df.group == g, prm].dropna()
            rows.append(dict(param=prm, group=g, n=len(x), mean=x.mean(), sd=x.std(ddof=1),
                             median=x.median(), q25=x.quantile(.25), q75=x.quantile(.75)))
    return pd.DataFrame(rows)


# ---- figure ----
def make_figure(df, groups, display, tests, counts, out_base, fs=1.0):
    """Swarm + mean bar per parameter, panel letters, no title."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    missing = [g for g in groups if g not in GROUP_COLOR]
    if missing:
        raise SystemExit(f"no colour assigned for group(s) {missing}; add them to "
                         "GROUP_COLOR rather than falling back to panel order")
    colors = {g: GROUP_COLOR[g] for g in groups}
    labels = [f"{display[g]}\n(n={counts[g]})" for g in groups]

    fig, axes = plt.subplots(2, 3, figsize=(7.2 * fs ** 0.55, 4.8 * fs ** 0.55))
    fig.patch.set_facecolor(SURFACE)

    for k, (ax, prm) in enumerate(zip(axes.ravel(), PARAMS)):
        ax.set_facecolor(SURFACE)
        sub = df[["group", prm]].dropna()
        sns.swarmplot(data=sub, x="group", y=prm, order=groups, hue="group",
                      hue_order=groups, palette=colors, ax=ax, size=2.8 * fs ** 0.7,
                      alpha=0.9, linewidth=0, legend=False)
        for i, g in enumerate(groups):
            m = sub.loc[sub.group == g, prm].mean()
            ax.hlines(m, i - 0.30, i + 0.30, color=INK, lw=1.4 * fs, zorder=10)

        ax.set_xlabel("")
        ax.set_ylabel(PARAM_LABEL[prm], fontsize=7.5 * fs, color=INK)
        ax.set_title(PARAM_TITLE[prm], fontsize=7.5 * fs, color=INK, pad=3 * fs)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(labels, fontsize=6.8 * fs, color=INK)
        ax.tick_params(axis="y", labelsize=6.5 * fs, colors=INK,
                       length=2.5 * fs, width=0.6 * fs)
        ax.tick_params(axis="x", length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
            ax.spines[side].set_linewidth(0.6 * fs)
        ax.grid(False)

        ax.text(-0.26, 1.10, PANEL_LETTERS[k], transform=ax.transAxes,
                fontsize=10 * fs, fontweight="bold", color=INK, va="top", ha="left")

        if len(groups) == 2:
            om = tests[(tests.param == prm) & (tests.role == "omnibus")].iloc[0]
            marked = (om.signif != "n.s." if "excludes_zero" in tests.columns
                      else om.p_reported < 0.05)
            sig = [(0, 1, om.p_reported)] if marked else []
        else:
            ph = tests[(tests.param == prm) & (tests.role == "posthoc")
                       & (tests.p_reported < 0.05)]
            sig = []
            for _, r in ph.iterrows():
                gi, gj = r.comparison.split(" vs ")
                sig.append((groups.index(gi), groups.index(gj), r.p_reported))
        if sig:
            sig.sort(key=lambda t: abs(t[1] - t[0]))
            lo, hi = ax.get_ylim()
            step = (hi - lo) * 0.13
            top = hi
            hier = "excludes_zero" in tests.columns
            for n, (i, j, pv) in enumerate(sig):
                y = top + step * n + step * 0.25
                ax.plot([i, i, j, j], [y, y + step * .16, y + step * .16, y],
                        lw=0.7 * fs, color=INK, clip_on=False)
                ax.text((i + j) / 2, y + step * .20, "*" if hier else stars(pv),
                        ha="center", va="bottom", fontsize=8 * fs, color=INK)
            ax.set_ylim(lo, top + step * (len(sig) + 0.35))

    fig.tight_layout(h_pad=1.9 * fs, w_pad=1.6 * fs)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=600, facecolor=SURFACE,
                    bbox_inches="tight")
    plt.close(fig)


def write_caption(species, stage_label, groups, display, counts, tests,
                  test_family, fdr_applied, path):
    n_groups = len(groups)
    if test_family == "hierarchical":
        omni = ("the group contrast from the two-stage hierarchical model "
                "(stage 1 fits each SESSION; stage 2 pools sessions with animal "
                "and group levels)")
        post = None
        eff = "the posterior median contrast in log units"
    elif test_family == "parametric":
        omni = ("Welch's t-test" if n_groups == 2
                else "Alexander-Govern Welch-type ANOVA")
        post = "Games-Howell post-hoc" if n_groups > 2 else None
        eff = "Hedges' g"
    else:
        omni = "Mann-Whitney U" if n_groups == 2 else "Kruskal-Wallis H"
        post = "Dunn post-hoc (Holm-adjusted within parameter)" if n_groups > 2 else None
        eff = "rank-biserial correlation" if n_groups == 2 else "Cliff's delta"

    L = []
    L.append(f"Figure. Model parameters by group, {species} ({stage_label.lower()}).")
    L.append("")
    gloss = {"HET": "Shank3 heterozygote", "HOM": "Shank3 homozygote"}
    L.append("Each point is one subject's posterior mean from the NPE fit; the "
             "horizontal bar is the group mean. Groups: "
             + ", ".join(
                 f"{display[g]}"
                 + (f" ({gloss[display[g]]})" if display[g] in gloss else "")
                 + f" n={counts[g]}" for g in groups) + ". "
             "Panels: " + ", ".join(
                 f"({PANEL_LETTERS[i]}) {PARAM_TITLE[p].lower()}"
                 for i, p in enumerate(PARAMS)) + ".")
    L.append("")
    if test_family == "hierarchical":
        L2 = ("Group differences were assessed with " + omni +
              "; effect sizes are " + eff + ". An asterisk marks a parameter "
              "whose 95% credible interval on the Shank3-WT contrast excludes "
              "zero. Note the points show one posterior mean per ANIMAL for "
              "display, whereas the test uses the session-level posterior, "
              "which retains within-animal precision that averaging to one "
              "point per animal discards.")
        L.append(L2)
        L.append("")
        L.append("p_lapse is not shown: it is not recoverable by the network "
                 "(negative common-test R^2), so a group contrast on it would "
                 "compare two priors rather than two groups.")
        L.append("")
        L.append("Statistics")
        L.append("-" * 70)
        for _, r in tests[tests.role == "omnibus"].iterrows():
            mark = "*" if r.excludes_zero else " "
            extra = ("" if not np.isfinite(r.get("p_per_animal", np.nan))
                     else f"   [per-animal Welch p={r.p_per_animal:.3f}]")
            L.append(f" {mark} {PARAM_TITLE[r.param]:<28s} "
                     f"contrast={r.statistic:+.4f} "
                     f"95% CrI [{r.lo95:+.4f}, {r.hi95:+.4f}] "
                     f"P(dir)={r.p_direction:.4f}{extra}")
        with open(path, "w") as f:
            f.write("\n".join(L) + "\n")
        return

    corr_sentence = (
        "Omnibus p-values were corrected across the six parameters with the "
        "Benjamini-Hochberg FDR procedure."
        if fdr_applied else
        "p-values are uncorrected across the six parameters."
        + (f" {post.split(' post-hoc')[0]} controls the family-wise error rate "
           "within each parameter's set of pairwise comparisons." if post else "")
    )
    L.append(f"Group differences were assessed with {omni}"
             + (f", followed by {post} where the omnibus test was significant" if post else "")
             + f"; effect sizes are {eff}. {corr_sentence} "
               "* p < 0.05, ** p < 0.01, *** p < 0.001.")
    L.append("")
    L.append("p_lapse is not shown: it is not recoverable by the network "
             "(negative common-test R^2), so a group contrast on it would "
             "compare two priors rather than two groups.")
    L.append("")
    L.append("Statistics")
    L.append("-" * 70)
    om = tests[tests.role == "omnibus"]
    plab = "p_FDR" if fdr_applied else "p"
    for _, r in om.iterrows():
        eff_txt = (f", {r.effect}={r.effect_size:.3f}"
                   if r.effect and np.isfinite(r.effect_size) else "")
        L.append(f"  {PARAM_TITLE[r.param]:<28s} {r.test}: "
                 f"stat={r.statistic:.3f}, {plab}={r.p_reported:.4g} ({r.signif})"
                 + eff_txt)
    ph = tests[tests.role == "posthoc"]
    if len(ph):
        L.append("")
        L.append("  Post-hoc:")
        for _, r in ph.iterrows():
            L.append(f"    {PARAM_TITLE[r.param]:<26s} {r.comparison:<14s} "
                     f"p={r.p_reported:.4g} ({r.signif}), "
                     f"{r.effect}={r.effect_size:.3f}")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", required=True, choices=sorted(SPECIES_GROUPS))
    ap.add_argument("--csv", required=True)
    ap.add_argument("--stage", default=None,
                    help="value of the `stage` column to keep (omit for humans)")
    ap.add_argument("--stage-label", default=None,
                    help="how the condition is named in the figure subtitle")
    ap.add_argument("--restrict-subjects", default=None,
                    help="optional CSV whose subject column defines the cohort to keep")
    ap.add_argument("--out", default="figures_model")
    ap.add_argument("--test", default="parametric",
                    choices=["parametric", "nonparametric"],
                    help="primary test family; the other is still computed and "
                         "written to the tests CSV as a sensitivity check")
    ap.add_argument("--font-scale", type=float, default=1.6,
                    help="multiplier on every text and line size. Default 1.6 is "
                         "sized for a talk; pass 1.0 for the compact "
                         "journal-column version.")
    ap.add_argument("--hier-contrasts", default=None,
                    help="stage-2 per_stage_contrasts.csv; when given, the "
                         "reported statistic is the session-level group contrast "
                         "instead of the per-animal test")
    ap.add_argument("--hier-stage", default=None,
                    help="stage key inside --hier-contrasts (defaults to --stage)")
    ap.add_argument("--fdr", action="store_true",
                    help="Benjamini-Hochberg across the six omnibus tests "
                         "(off by default: reported p-values are uncorrected)")
    args = ap.parse_args()

    groups, display = SPECIES_GROUPS[args.species]
    subj_col = SUBJECT_COL[args.species]
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.csv)
    n_all = df[subj_col].nunique()
    if args.stage:
        if "stage" not in df.columns:
            raise SystemExit(f"--stage given but {args.csv} has no `stage` column")
        df = df[df.stage == args.stage].copy()
        if df.empty:
            raise SystemExit(f"no rows with stage == {args.stage!r}")
    if args.restrict_subjects:
        keep = pd.read_csv(args.restrict_subjects)
        keep_ids = set(keep[subj_col].unique()) if subj_col in keep.columns \
            else set(keep.iloc[:, 0].unique())
        before = df[subj_col].nunique()
        df = df[df[subj_col].isin(keep_ids)].copy()
        print(f"  cohort restriction: {before} -> {df[subj_col].nunique()} subjects")

    missing = [g for g in groups if g not in set(df.group)]
    if missing:
        raise SystemExit(f"groups absent from {args.csv}: {missing}; "
                         f"found {sorted(set(df.group))}")
    df = df[df.group.isin(groups)].copy()
    if df[subj_col].duplicated().any():
        dup = sorted(df.loc[df[subj_col].duplicated(), subj_col])
        raise SystemExit(f"more than one row per subject -- did you forget --stage? {dup[:5]}")

    counts = df.group.value_counts().reindex(groups).to_dict()
    print(f"{args.species}: {len(df)} subjects of {n_all} in file; per group {counts}")

    if args.hier_contrasts:
        if len(groups) != 2:
            raise SystemExit("--hier-contrasts currently assumes a 2-group contrast")
        tests = hierarchical_tests(args.hier_contrasts,
                                   args.hier_stage or args.stage, groups)
        per_animal = run_tests(df, groups, family=args.test, fdr=args.fdr)
        tests = tests.merge(
            per_animal[["param", "p_reported"]].rename(
                columns={"p_reported": "p_per_animal"}), on="param", how="left")
    else:
        tests = run_tests(df, groups, family=args.test, fdr=args.fdr)
    desc = descriptives(df, groups)

    stage_label = args.stage_label or args.stage or "single session"
    base = os.path.join(args.out, f"{args.species}_params")
    make_figure(df, groups, display, tests, counts, out_base=base,
                fs=args.font_scale)
    write_caption(args.species, stage_label, groups, display, counts, tests,
                  "hierarchical" if args.hier_contrasts else args.test,
                  bool(args.fdr), f"{base.replace('_params','')}_caption.txt")

    tests.to_csv(f"{base.replace('_params','')}_tests.csv", index=False)
    desc.to_csv(f"{base.replace('_params','')}_descriptives.csv", index=False)
    with open(f"{base.replace('_params','')}_manifest.json", "w") as f:
        json.dump(dict(species=args.species, source_csv=os.path.abspath(args.csv),
                       source_sha256=sha256(args.csv), stage=args.stage,
                       stage_label=stage_label, params=PARAMS,
                       groups=groups, per_group_n=counts,
                       test_family=("hierarchical" if args.hier_contrasts
                                    else args.test),
                       per_animal_test=args.test,
                       hier_contrasts=(os.path.abspath(args.hier_contrasts)
                                       if args.hier_contrasts else None),
                       hier_contrasts_sha256=(sha256(args.hier_contrasts)
                                              if args.hier_contrasts else None),
                       hier_stage=(args.hier_stage or args.stage
                                   if args.hier_contrasts else None),
                       fdr_applied=bool(args.fdr),
                       restrict_subjects=(os.path.abspath(args.restrict_subjects)
                                          if args.restrict_subjects else None),
                       n_subjects=int(len(df))), f, indent=2)

    om = tests[tests.role == "omnibus"]
    if args.hier_contrasts:
        print(f"\nSession-level stage-2 contrasts ({args.hier_stage or args.stage}); "
              "* = 95% CrI excludes zero:")
        print(om[["param", "statistic", "lo95", "hi95", "p_direction", "signif",
                  "p_per_animal"]]
              .to_string(index=False, float_format=lambda v: f"{v:9.4f}"))
        print("  (p_per_animal = the per-animal Welch test on the plotted points, "
              "shown so the two analyses can be compared)")
    else:
        corr = "BH-FDR across parameters" if args.fdr else "UNCORRECTED"
        print(f"\nOmnibus ({args.test}, {corr}):")
        print(om[["param", "test", "statistic", "p_reported", "signif",
                  "effect", "effect_size", "p_raw_other"]]
              .to_string(index=False, float_format=lambda v: f"{v:9.4f}"))
        print("  (p_raw_other = same test under the other family, as a sensitivity check)")
    ph = tests[tests.role == "posthoc"]
    if len(ph):
        print("\nPost-hoc:")
        print(ph[["param", "test", "comparison", "p_reported", "signif", "effect_size"]]
              .to_string(index=False, float_format=lambda v: f"{v:9.4f}"))
    print(f"\nWrote {base}.png/.svg/.pdf and the tests/descriptives/manifest CSVs")


if __name__ == "__main__":
    main()
