#!/usr/bin/env python
"""Task measures vs Vineland-3 ABC with VABS on x, TD vs NDD (ASD, PMS, FMR1, 16p, DYRK1A pooled).

Input is subjects_merged.csv from vabs_correlations.py run with all fitted groups; accuracy for
groups absent from figures_behaviour/human_per_subject.csv is recomputed with the same loader.

Usage: env GROUPS=TD,ASD,PMS,FMR1,16p OUTDIR=vabs_outputs_ndd PYTHONPATH=src \
           .venv/bin/python scripts/vabs_correlations.py
       PYTHONPATH=src .venv/bin/python scripts/vabs_ndd_figure.py
Out:   figures_vabs/human_vabs_ndd.{png,svg,pdf} + _tests.csv, _caption.txt, _manifest.json
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from behaviour_figures import load_human, per_subject_table  # noqa: E402
from model_param_figures import GROUP_COLOR, INK, OKABE_ITO, SURFACE, sha256  # noqa: E402
from vabs_figure import MEASURES, SHORT, XLABEL, _letter, _style, boot_ci, stars  # noqa: E402

MERGED = os.environ.get("MERGED_CSV", os.path.join(ROOT, "vabs_outputs_ndd/subjects_merged.csv"))
COHORT = os.environ.get("COHORT_CSV", os.path.join(ROOT, "human_cohort_geode_171.csv"))
OUTDIR = os.environ.get("OUTDIR", os.path.join(ROOT, "figures_vabs"))
FS = float(os.environ.get("FONT_SCALE", 1.6))
NDD_GROUPS = ["ASD", "PMS", "FMR1", "16p", "DYRK1A"]
SCOPES = ["NDD", "TD"]
COLOR = {"TD": GROUP_COLOR["TD"], "NDD": OKABE_ITO["vermillion"]}


def load() -> pd.DataFrame:
    df = pd.read_csv(MERGED)
    miss = df.accuracy.isna()
    if miss.any():
        d, omis = load_human(COHORT, {})
        acc = per_subject_table(d, omis).set_index("subject").accuracy
        have = df.loc[~miss].set_index("subject").accuracy
        if not np.allclose(acc.reindex(have.index), have):
            raise SystemExit("recomputed accuracy does not match figures_behaviour")
        df.loc[miss, "accuracy"] = df.loc[miss, "subject"].map(acc)
    df = df.dropna(subset=MEASURES + ["vabs_abc", "group"]).copy()
    unknown = set(df.group) - set(NDD_GROUPS) - {"TD"}
    if unknown:
        raise SystemExit(f"unassigned groups {unknown}")
    df["scope"] = np.where(df.group == "TD", "TD", "NDD")
    return df


def tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sc in SCOPES:
        d = df[df.scope == sc]
        for m in MEASURES:
            x, y = d.vabs_abc.to_numpy(float), d[m].to_numpy(float)
            rho, p = stats.spearmanr(x, y)
            lo, hi = boot_ci(x, y)
            rows.append({"scope": sc, "measure": m, "n": len(d), "rho": rho, "ci_lo": lo,
                         "ci_hi": hi, "p": p})
    t = pd.DataFrame(rows)
    for sc in SCOPES:
        k = t.scope == sc
        t.loc[k, "q_fdr"] = multipletests(t.loc[k, "p"], method="fdr_bh")[1]
    return t


def make_figure(df: pd.DataFrame, t: pd.DataFrame, out_base: str, fs: float) -> None:
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 4, figsize=(9.8 * fs ** 0.55, 4.9 * fs ** 0.55))
    ax = axes.ravel()
    ts = t.set_index(["scope", "measure"])
    for k, m in enumerate(MEASURES):
        a = ax[k]
        _style(a, fs)
        _letter(a, k, fs)
        for sc in ["TD", "NDD"]:
            d = df[df.scope == sc]
            a.scatter(d.vabs_abc, d[m], s=7.0 * fs ** 0.7, color=COLOR[sc], alpha=0.8,
                      linewidth=0, zorder=2)
        for j, sc in enumerate(SCOPES):
            d = df[df.scope == sc]
            sl, ic, *_ = stats.theilslopes(d[m].to_numpy(float), d.vabs_abc.to_numpy(float))
            xs = np.array([d.vabs_abc.min(), d.vabs_abc.max()])
            a.plot(xs, ic + sl * xs, color=COLOR[sc], lw=1.3 * fs, zorder=3)
            r = ts.loc[(sc, m)]
            a.text(0.03, 0.97 - 0.11 * j, f"{sc} $\\rho$ = {r.rho:+.2f} {stars(r.q_fdr)}",
                   transform=a.transAxes, fontsize=6.0 * fs, color=COLOR[sc], va="top",
                   ha="left", zorder=5,
                   bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.0, alpha=0.85))
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + (hi - lo) * 0.28)
        a.set_ylabel(XLABEL[m], fontsize=7.5 * fs, color=INK, labelpad=1.5 * fs)
        if k >= 4 or k == 3:
            a.set_xlabel("VABS composite", fontsize=7.5 * fs, color=INK)

    a = ax[7]
    _style(a, fs)
    _letter(a, 7, fs)
    ypos = np.arange(len(MEASURES))[::-1]
    a.axvline(0, color=INK, lw=0.6 * fs, ls=(0, (3, 3)), zorder=1)
    for j, sc in enumerate(SCOPES):
        d = t[t.scope == sc].set_index("measure").reindex(MEASURES)
        dy = 0.15 if j == 0 else -0.15
        a.hlines(ypos + dy, d.ci_lo, d.ci_hi, color=COLOR[sc], lw=1.0 * fs, zorder=2)
        a.scatter(d.rho, ypos + dy, s=16 * fs ** 0.7, color=COLOR[sc], zorder=3)
    a.set_yticks(ypos, [SHORT[m] for m in MEASURES], fontsize=7.0 * fs, color=INK)
    a.set_xlabel(r"Spearman $\rho$ with VABS", fontsize=7.5 * fs, color=INK, labelpad=1.5 * fs)

    handles = [plt.Line2D([], [], marker="o", ls="-", color=COLOR[sc], lw=1.3 * fs,
                          markersize=3.6 * fs ** 0.7,
                          label=f"{sc} (n={int((df.scope == sc).sum())})") for sc in SCOPES]
    fig.legend(handles=handles, fontsize=6.3 * fs, frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, -0.035), handletextpad=0.5, columnspacing=1.6)
    fig.tight_layout(h_pad=2.4 * fs, w_pad=1.9 * fs)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=600, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def caption(df: pd.DataFrame, t: pd.DataFrame) -> str:
    comp = df[df.scope == "NDD"].group.value_counts()
    L = ["Task measures against the Vineland-3 Adaptive Behavior Composite, TD vs NDD.", "",
         f"NDD pools every non-TD diagnosis (n = {int((df.scope == 'NDD').sum())}: "
         + ", ".join(f"{g} {n}" for g, n in comp.items()) + f"); TD n = "
         f"{int((df.scope == 'TD').sum())}. DYRK1A has no fitted subject (no qualifying visit). "
         "Panels A-F are the six free parameters, posterior means from the per-subject "
         "stage-1 fit; G is observed accuracy (test trials, omissions excluded). VABS is on x. "
         "Lines are Theil-Sen fits within each group. rho is Spearman within the group; stars "
         "are BH-FDR across the 7 measures within that group: *** q<.001, ** q<.01, * q<.05. "
         "Panel H: rho with bootstrap 95% CI (10,000 resamples of subjects).", ""]
    for _, r in t.iterrows():
        L.append(f"  {r.scope:4s} {r.measure:9s} n = {r.n}, rho = {r.rho:+.2f} "
                 f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}], p = {r.p:.4f}, q = {r.q_fdr:.4f}")
    L += ["", "p_lapse is not shown (unrecoverable in humans)."]
    return "\n".join(L)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    df = load()
    t = tests(df)
    base = os.path.join(OUTDIR, "human_vabs_ndd")
    t.to_csv(f"{base}_tests.csv", index=False)
    make_figure(df, t, base, FS)
    with open(f"{base}_caption.txt", "w") as f:
        f.write(caption(df, t) + "\n")
    with open(f"{base}_manifest.json", "w") as f:
        json.dump({"script": os.path.relpath(__file__, ROOT),
                   "run": datetime.now().isoformat(timespec="seconds"),
                   "input": {"path": MERGED, "sha256": sha256(MERGED)},
                   "cohort": {"path": COHORT, "sha256": sha256(COHORT)},
                   "n": len(df), "per_scope": df.scope.value_counts().to_dict(),
                   "per_group": df.group.value_counts().to_dict(),
                   "ndd_groups": NDD_GROUPS, "measures": MEASURES}, f, indent=2)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
