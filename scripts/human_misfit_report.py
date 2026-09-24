"""Merge the human-misfit diagnostics (from human_ppc_stimulus_diagnosis.py and
human_rt_shape_and_sweep.py) into summary CSVs and one figure.

Usage: PYTHONPATH=src .venv/bin/python scripts/human_misfit_report.py
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("OUTDIR", "hierarchical/human_accuracy_misfit")

# house palette (scripts/hierarchical_report.py)
SERIES = ["#2a78d6", "#eb6834"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8983"
GRID = "#e3e2dd"
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": INK_2, "axes.linewidth": 0.8,
})


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)


def main() -> None:
    summ = pd.concat([pd.read_csv(f) for f in
                      sorted(glob.glob(os.path.join(OUT, "run*/variant_summary.csv")))],
                     ignore_index=True).drop_duplicates("variant", keep="last")
    summ.to_csv(os.path.join(OUT, "variant_summary_all.csv"), index=False)
    per = pd.concat([pd.read_csv(f) for f in
                     sorted(glob.glob(os.path.join(OUT, "run*/variant_per_unit.csv")))],
                    ignore_index=True).drop_duplicates(["variant", "unit"], keep="last")
    per.to_csv(os.path.join(OUT, "variant_per_unit_all.csv"), index=False)
    S = summ.set_index("variant")

    obs_acc = float(S.loc["trunc", "obs_accuracy"])
    obs_sd = float(S.loc["trunc", "obs_sd_rt"])
    obs_rt = float(S.loc["trunc", "obs_mean_rt"])

    steps = [("current PPC\n(truncated stimulus)", "trunc"),
             ("+ counterfactual\nstimulus extension", "ext"),
             ("+ $p_{lapse}=0$", "ext_nolapse")]
    dec = []
    for i, (lab, v) in enumerate(steps):
        prev = steps[i - 1][1] if i else None
        dec.append(dict(step=lab.replace("\n", " "), variant=v,
                        ppc_accuracy=float(S.loc[v, "ppc_accuracy"]),
                        acc_gap_pts=100 * (S.loc[v, "ppc_accuracy"] - obs_acc),
                        d_acc_pts=(np.nan if prev is None else
                                   100 * (S.loc[v, "ppc_accuracy"] - S.loc[prev, "ppc_accuracy"])),
                        ppc_sd_rt=float(S.loc[v, "ppc_sd_rt"]),
                        sd_excess=float(S.loc[v, "ppc_sd_rt"]) - obs_sd,
                        d_sd=(np.nan if prev is None else
                              float(S.loc[v, "ppc_sd_rt"] - S.loc[prev, "ppc_sd_rt"])),
                        ppc_mean_rt=float(S.loc[v, "ppc_mean_rt"])))
    dec = pd.DataFrame(dec)
    dec.to_csv(os.path.join(OUT, "gap_decomposition.csv"), index=False)
    print(dec.round(4).to_string(index=False))

    # ---- prior coverage --------------------------------------------------
    pri = None
    f = glob.glob(os.path.join(OUT, "run*/sim_prior_ext.npz"))
    if f:
        z = np.load(f[0], allow_pickle=True)
        pri = z["sim"][:, :, 0].reshape(-1)          # per-draw session accuracy
        pri = pri[np.isfinite(pri)]
        rows = [dict(source="prior_v2_human", n_draws=int(pri.size),
                     mean=float(pri.mean()), q2_5=float(np.percentile(pri, 2.5)),
                     q50=float(np.percentile(pri, 50)),
                     q97_5=float(np.percentile(pri, 97.5)), max=float(pri.max()),
                     obs_group_accuracy=obs_acc,
                     frac_draws_ge_obs=float((pri >= obs_acc).mean()),
                     pctile_of_obs=float((pri < obs_acc).mean() * 100))]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "prior_coverage.csv"), index=False)
        print(pd.DataFrame(rows).round(4).to_string(index=False))

    diff = None
    p = os.path.join(OUT, "rt_shape_by_difficulty.csv")
    if os.path.exists(p):
        diff = pd.read_csv(p)

    # ---- figure ----------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2))

    # A accuracy waterfall
    ax = axes[0, 0]; _clean(ax)
    x = np.arange(len(dec))
    ax.bar(x, 100 * dec.ppc_accuracy, color=SERIES[0], width=0.6, zorder=3)
    ax.axhline(100 * obs_acc, color=INK, lw=1.4, ls=(0, (4, 3)), zorder=4)
    ax.text(len(dec) - 0.4, 100 * obs_acc + 0.25, f"observed {100*obs_acc:.1f}%",
            ha="right", fontsize=8, color=INK)
    for xi, (a, g) in enumerate(zip(dec.ppc_accuracy, dec.acc_gap_pts)):
        ax.text(xi, 100 * a + 0.25, f"{100*a:.1f}%\n({g:+.1f})", ha="center",
                fontsize=8, color=INK_2)
    ax.set_xticks(x); ax.set_xticklabels([s for s, _ in steps], fontsize=7.6)
    ax.set_ylim(65, 81); ax.set_ylabel("group mean accuracy (%)")
    ax.set_title("A   Where the 7.6-point accuracy gap comes from",
                 loc="left", color=INK, fontweight="bold")

    # B sd(RT) waterfall
    ax = axes[0, 1]; _clean(ax)
    ax.bar(x, dec.ppc_sd_rt, color=SERIES[1], width=0.6, zorder=3)
    ax.axhline(obs_sd, color=INK, lw=1.4, ls=(0, (4, 3)), zorder=4)
    ax.text(len(dec) - 0.4, obs_sd + 0.02, f"observed {obs_sd:.2f} s", ha="right",
            fontsize=8, color=INK)
    for xi, s in enumerate(dec.ppc_sd_rt):
        ax.text(xi, s + 0.02, f"{s:.2f}", ha="center", fontsize=8, color=INK_2)
    ax.set_xticks(x); ax.set_xticklabels([s for s, _ in steps], fontsize=7.6)
    ax.set_ylim(0.8, 1.65); ax.set_ylabel("mean within-subject SD of RT (s)")
    ax.set_title("B   ... and the RT over-dispersion", loc="left", color=INK,
                 fontweight="bold")

    # C species control
    ax = axes[0, 2]; _clean(ax)
    labs, vals, cols = [], [], []
    for v, lab in [("trunc", "human\ntruncated\n(as recorded)"),
                   ("ext", "human\nextended"),
                   ("marm_notrunc", "marmoset\nfull 40 bins\n(as recorded)"),
                   ("marm_trunc", "marmoset\ntruncated at\nits own RT")]:
        if v in S.index:
            labs.append(lab); vals.append(100 * float(S.loc[v, "acc_gap"]))
            cols.append(SERIES[0] if v.startswith(("trunc", "ext")) else SERIES[1])
    ax.bar(np.arange(len(vals)), vals, color=cols, width=0.6, zorder=3)
    ax.axhline(0, color=INK, lw=1.0)
    for xi, vv in enumerate(vals):
        ax.text(xi, vv - 0.45, f"{vv:+.1f}", ha="center", fontsize=8, color=INK_2)
    ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels(labs, fontsize=6.8)
    ax.set_ylabel("PPC accuracy - observed (points)")
    ax.set_title("C   The artefact is about the STIMULUS RECORD,\n      not the species",
                 loc="left", color=INK, fontweight="bold")

    # D prior coverage
    ax = axes[1, 0]; _clean(ax)
    if pri is not None:
        ax.hist(100 * pri, bins=40, color=INK_MUTED, alpha=0.85, zorder=3)
        ax.axvline(100 * obs_acc, color=SERIES[1], lw=1.8, zorder=4)
        ax.text(0.02, 0.97,
                f"observed group accuracy {100*obs_acc:.1f}% (orange)\n"
                f"sits at the {100*(pri<obs_acc).mean():.0f}th percentile of the prior\n"
                f"predictive; {100*(pri>=obs_acc).mean():.0f}% of prior draws exceed it",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.6, color=INK)
        ax.set_xlabel("session accuracy from a human v2 PRIOR draw (%)")
        ax.set_ylabel("prior draws")
    ax.set_title("D   Prior coverage of 77.7% accuracy", loc="left", color=INK,
                 fontweight="bold")

    # E per-subject sd(RT): observed vs predicted, before/after
    ax = axes[1, 1]; _clean(ax)
    for v, c, lab in [("trunc", SERIES[0], "truncated"), ("ext_nolapse", SERIES[1],
                                                          "extended, $p_{lapse}=0$")]:
        d = per[per.variant == v]
        if len(d):
            ax.scatter(d.obs_sd_rt, d.ppc_sd_rt, s=13, color=c, alpha=0.75,
                       edgecolor="none", label=lab, zorder=3)
    lim = [0.3, 3.2]
    ax.plot(lim, lim, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("observed SD of RT (s)"); ax.set_ylabel("predicted SD of RT (s)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("E   Per-subject RT dispersion", loc="left", color=INK,
                 fontweight="bold")

    # F accuracy by difficulty
    ax = axes[1, 2]; _clean(ax)
    if diff is not None:
        xx = np.arange(len(diff))
        ax.bar(xx - 0.19, 100 * diff.obs_acc, width=0.36, color=INK,
               label="observed", zorder=3)
        ax.bar(xx + 0.19, 100 * diff.ppc_acc, width=0.36, color=SERIES[0],
               label="PPC, extended", zorder=3)
        ax.set_xticks(xx)
        ax.set_xticklabels([s.split(" ")[-1] for s in diff.difficulty], fontsize=7.6)
        ax.set_ylim(55, 90)
        ax.set_xlabel("trial difficulty ($p_R$ split)")
        ax.set_ylabel("accuracy (%)")
        ax.legend(frameon=False, loc="upper left")
    ax.set_title("F   Residual deficit is uniform across difficulty", loc="left",
                 color=INK, fontweight="bold")

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"fig_human_misfit.{ext}"), dpi=170,
                    bbox_inches="tight")
    print("wrote", os.path.join(OUT, "fig_human_misfit.png"))


if __name__ == "__main__":
    main()
