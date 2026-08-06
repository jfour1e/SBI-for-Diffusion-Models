#!/usr/bin/env python
"""Marmoset genotype x stage figure: how the Shank3-WT contrast changes with difficulty.

Form: the data's job is CHANGE ALONG AN ORDERED AXIS with uncertainty, so each parameter is
a small multiple over stages ordered by evidence reliability — not a bar chart, and not the
stage-averaged forest, which is exactly what hides a sign-flipping effect (the drift main
effect averages to ~0 precisely because it crosses over).

Colour encodes POLARITY (a diverging pair: which genotype is higher) because that is the
point of the figure; position encodes magnitude; marker fill encodes whether the 95% CrI
excludes zero. Three separate channels, so nothing rests on colour alone.

    python scripts/marmoset_stage_figure.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIT = os.environ.get("FIT", "hierarchical/marmoset")
OUTDIR = os.environ.get("OUTDIR", "hierarchical/figures_marmoset")
DPI = int(os.environ.get("DPI", "300"))

# Reference palette: slot 2 orange (Shank3 higher) / slot 1 blue (Shank3 lower) as the
# diverging pair, with a neutral grey midpoint at the null.
POS, NEG = "#eb6834", "#2a78d6"
SURFACE, INK, INK_2, INK_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8983", "#e3e2dd"

STAGES = ["100-0", "90-10", "80-20", "70-30", "60-40", "randomProb"]
# randomProb has no fixed pulse reliability, so it is set apart by a gap rather than being
# implied to sit one step beyond 60-40 on a coherence axis.
XPOS = [0, 1, 2, 3, 4, 5.6]
PARAM_ORDER = ["v", "w_err", "p_lapse", "tau", "B", "a0", "w_corr"]
PARAM_LABEL = {
    "v": "$v$   drift", "w_err": "$w_{err}$   post-error", "p_lapse": "$p_{lapse}$   lapse",
    "tau": r"$\tau$   non-decision t", "B": "$B$   boundary", "a0": "$a_0$   start point",
    "w_corr": "$w_{corr}$   post-correct",
}
HEADLINE = {"v", "w_err"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK_2, "axes.linewidth": 0.8,
})


def panel(ax, sub, name, headline):
    sub = sub.set_index("stage").reindex(STAGES).reset_index()
    med = sub["median"].to_numpy()
    lo, hi = sub["lo95"].to_numpy(), sub["hi95"].to_numpy()
    sig = sub["excludes_zero"].to_numpy()

    ax.axhline(0, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
    # Connecting line stays neutral: it shows the trajectory, not the polarity.
    ax.plot(XPOS, med, color=INK_MUTED, lw=1.2, alpha=0.55, zorder=3)
    for x, m, l, h, s in zip(XPOS, med, lo, hi, sig):
        c = POS if m > 0 else NEG
        ax.plot([x, x], [l, h], color=c, lw=2.0, solid_capstyle="round",
                alpha=1.0 if s else 0.45, zorder=4)
        ax.plot([x], [m], marker="o", ms=8, mfc=c if s else SURFACE, mec=c, mew=1.8,
                zorder=5, linestyle="none")

    ax.set_xticks(XPOS)
    ax.set_xticklabels(STAGES, rotation=45, ha="right", color=INK_2)
    ax.set_xlim(-0.5, 6.1)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_title(PARAM_LABEL[name], loc="left", color=INK,
                 fontweight="bold" if headline else "normal")
    if headline:
        ax.set_facecolor("#f4f2ec")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_csv(os.path.join(FIT, "per_stage_contrasts.csv"))

    fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.6))
    axes = axes.ravel()
    for ax, name in zip(axes, PARAM_ORDER):
        panel(ax, df[df.param == name].copy(), name, name in HEADLINE)
    axes[0].set_ylabel("Shank3 − WT  (unconstrained)", color=INK_2)
    axes[4].set_ylabel("Shank3 − WT  (unconstrained)", color=INK_2)

    # Last cell carries the legend and the reading instructions instead of an 8th parameter.
    lg = axes[7]
    lg.axis("off")
    handles = [
        Line2D([], [], color=POS, marker="o", ms=8, lw=2, mew=1.8, mfc=POS, mec=POS,
               label="Shank3 higher"),
        Line2D([], [], color=NEG, marker="o", ms=8, lw=2, mew=1.8, mfc=NEG, mec=NEG,
               label="Shank3 lower"),
        Line2D([], [], color=INK_MUTED, marker="o", ms=8, lw=0, mfc=SURFACE,
               mec=INK_MUTED, mew=1.8, label="95% CrI includes 0"),
    ]
    lg.legend(handles=handles, loc="upper left", frameon=False, bbox_to_anchor=(-0.05, 0.98))
    lg.text(-0.05, 0.44,
            "Shaded panels: significant\ngenotype × stage interaction.\n\n"
            "Stages run easiest → hardest.\nrandomProb is set apart: its\n"
            "pulse reliability varies trial\nto trial, so it is a factor level\n"
            "with no coherence value.",
            transform=lg.transAxes, fontsize=7.6, color=INK_2, va="top", linespacing=1.5)

    fig.suptitle("Marmoset genotype effect depends on evidence reliability",
                 x=0.005, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.005, 0.945,
             "Three-level hierarchical fit: 2123 sessions, 49 animals (WT 34 / Shank3 15), "
             "engagement modelled as a session covariate.\n"
             "Drift crosses over — Shank3 higher on the easiest condition, lower as evidence "
             "degrades (100-0 vs randomProb: +0.330 [+0.223, +0.438], P=1.000).\n"
             "The stage-AVERAGED drift effect is ~0 precisely because of this crossover, "
             "which is why a main-effect-only analysis misses it.",
             fontsize=7.8, color=INK_MUTED, va="top", linespacing=1.6)

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUTDIR, f"marmoset_stage_contrasts.{ext}"),
                    dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    out = df[["param", "stage", "median", "lo95", "hi95", "p_direction", "excludes_zero"]]
    out.to_csv(os.path.join(OUTDIR, "marmoset_stage_contrasts.csv"), index=False)
    print(f"Wrote figure + table to {OUTDIR}")
    print(f"significant per-stage contrasts: {int(df.excludes_zero.sum())}/{len(df)}")


if __name__ == "__main__":
    main()
