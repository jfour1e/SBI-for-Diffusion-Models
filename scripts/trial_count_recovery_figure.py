#!/usr/bin/env python
"""Human cohort NPE recovery vs trials per subject on the 50-190 trial sweep.

Env vars:
  RUN       sweep dir with summary_{group,units}.csv (default cohort_npe_runs/ens_varn_trials)
  BASELINE  optional second sweep dir, drawn dashed as "original" with RUN as "fine-tuned"
  NAME      output stem (default trial_count_recovery)
  OUT_DIR   default figures_trial_recovery
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from model_param_figures import GROUP_COLOR, PARAM_LABEL, PARAMS  # noqa: E402
from prior_robustness_figures import GRID, INK, INK_2, INK_MUTED, SERIES, SURFACE  # noqa: E402

RUN = ROOT / os.environ.get("RUN", "cohort_npe_runs/ens_varn_trials")
BASELINE = ROOT / os.environ["BASELINE"] if os.environ.get("BASELINE") else None
NAME = os.environ.get("NAME", "trial_count_recovery")
OUT = ROOT / os.environ.get("OUT_DIR", "figures_trial_recovery")
TRAIN_MIN = 147
K_COHORTS = 256
CONTRASTS = [("ASD", "contrast[ASD-TD]"), ("PMS", "contrast[PMS-TD]")]


def symbol(p: str) -> str:
    return PARAM_LABEL[p].split(" (")[0]


def load(run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = pd.read_csv(run / "summary_group.csv")
    u = pd.read_csv(run / "summary_units.csv")
    return g, u[u.group == "all"]


def series(g: pd.DataFrame, u: pd.DataFrame, p: str) -> list[list[tuple]]:
    up = u[u.param == p].sort_values("trials")
    ls = g[g.quantity == f"log_sigma.{p}"].sort_values("trials")
    return [
        [(up.trials, up.r2, SERIES[0], None)],
        [(up.trials, up.cov90, SERIES[0], None)],
        [(ls.trials, ls.mean_z, SERIES[0], None)],
        [(d.trials, d.cov90, GROUP_COLOR[grp], f"{grp}−TD")
         for grp, q in CONTRASTS for d in [g[g.quantity == f"{q}.{p}"].sort_values("trials")]],
    ]


def main() -> None:
    runs = [(load(RUN), {"ls": "-", "alpha": 1.0, "zorder": 3})]
    if BASELINE is not None:
        runs.insert(0, (load(BASELINE), {"ls": "--", "alpha": 0.45, "zorder": 2}))
    trials = np.sort(runs[-1][0][0].trials.unique())
    band = 2 * np.sqrt(0.9 * 0.1 / K_COHORTS)

    rows = [
        ("Per-subject recovery $R^2$", (0.6, 1.0)),
        ("Per-subject 90% coverage", (0.7, 1.0)),
        ("Between-subject SD bias\n(posterior SDs)", (-0.5, 3.6)),
        ("Group contrast\n90% coverage", (0.7, 1.0)),
    ]
    fig, axes = plt.subplots(len(rows), len(PARAMS), figsize=(11, 7.6), sharex=True, sharey="row")
    fig.patch.set_facecolor(SURFACE)
    for c, p in enumerate(PARAMS):
        for r, (ylabel, ylim) in enumerate(rows):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            ax.axvspan(trials.min() - 10, TRAIN_MIN, color=GRID, alpha=0.6, lw=0, zorder=0)
            if r in (1, 3):
                ax.axhline(0.9, color=INK_MUTED, lw=0.8, ls="--", zorder=1)
            if r == 3:
                for y in (0.9 - band, 0.9 + band):
                    ax.axhline(y, color=INK_MUTED, lw=0.6, ls=":", zorder=1)
            if r == 2:
                ax.axhline(0.0, color=INK_MUTED, lw=0.8, ls="--", zorder=1)
            for (g, u), style in runs:
                for x, y, col, lab in series(g, u, p)[r]:
                    ax.plot(x, y, marker="o", color=col, lw=1.5, ms=4, mec=SURFACE, mew=0.8,
                            label=lab if style["ls"] == "-" else None, **style)
            ax.set_ylim(*ylim)
            ax.set_xlim(trials.min() - 10, trials.max() + 10)
            ax.set_xticks([50, 90, 130, 170])
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(INK_2)
            ax.tick_params(colors=INK_2, labelsize=8)
            if c == 0:
                ax.set_ylabel(ylabel, color=INK, fontsize=9)
            if r == 0:
                ax.text(0.5, 1.06, symbol(p), transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=12, color=INK)
            if r == len(rows) - 1:
                ax.set_xlabel("Trials per subject", color=INK, fontsize=9)
    shade = "below original\ntraining range" if BASELINE is not None else "outside\ntraining\nrange"
    axes[0, 0].text((trials.min() - 10 + TRAIN_MIN) / 2, 0.62, shade, ha="center", va="bottom",
                    fontsize=7, color=INK_2)
    axes[-1, -1].legend(loc="lower right", frameon=False, fontsize=8, handlelength=1.5)
    rect = (0, 0, 1, 1)
    if BASELINE is not None:
        handles = [Line2D([], [], color=INK_2, lw=1.5, ls="-", label="fine-tuned (50-256 trials)"),
                   Line2D([], [], color=INK_2, lw=1.5, ls="--", alpha=0.45, label="original (147-256 trials)")]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5, handlelength=2.5)
        rect = (0, 0.035, 1, 1)
    fig.tight_layout(h_pad=1.0, w_pad=0.6, rect=rect)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{NAME}.{ext}", dpi=600, facecolor=SURFACE)
    compare = (" Dashed, faded: the original network (trained on 147-256 trials); solid: the network "
               "fine-tuned on 50-256 trials." if BASELINE is not None else "")
    (OUT / f"{NAME}_caption.md").write_text(
        "Parameter recovery of the human cohort NPE (4-seed ensembles) as a function of trials "
        f"per subject. Each point is {K_COHORTS} simulated cohorts at the geode171 group sizes "
        "(ASD 107, TD 51, PMS 9), every subject with the same trial count. Grey band: below the "
        f"original training range ({TRAIN_MIN}-256 trials).{compare} Rows 1-2: per-subject posteriors "
        "pooled over subjects (R², 90% interval coverage). Row 3: mean (posterior mean − truth)/posterior "
        "SD of the log between-subject SD. Row 4: 90% coverage of group-mean contrasts vs TD; dotted "
        "lines are ±2 binomial SE around 0.9.\n")
    (OUT / f"{NAME}_manifest.json").write_text(json.dumps({
        "inputs": [str((run / f).relative_to(ROOT)) for run in [RUN] + ([BASELINE] if BASELINE else [])
                   for f in ("summary_group.csv", "summary_units.csv")],
        "trials": [int(t) for t in trials], "k_cohorts": K_COHORTS, "train_min_trials": TRAIN_MIN,
    }, indent=1))
    print(f"wrote {OUT}/{NAME}.{{png,svg,pdf}}")


if __name__ == "__main__":
    main()
