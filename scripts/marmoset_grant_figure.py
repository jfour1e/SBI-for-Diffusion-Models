#!/usr/bin/env python
"""Grant figure: marmoset Shank3-WT contrasts on the three hardest conditions.

Deliberately spare. Form is a grouped forest: parameters on y, contrast on x, one marker per
condition. With only three conditions a trend-over-x panel would be misleading (three points
do not show a trend), so the conditions become grouped marks instead.

Conditions are ORDERED, so they get a sequential single-hue ramp (light = easier, dark =
harder) rather than categorical hues. Fill encodes whether the 95% CrI excludes zero, so
credibility never rests on colour.

    python scripts/marmoset_grant_figure.py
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

# Three hardest conditions, easiest -> hardest, with display names.
STAGES = [("70-30", "70/30"), ("60-40", "60/40"), ("randomProb", "Random")]
# Sequential blue ramp: light -> dark with increasing difficulty.
RAMP = ["#9dc3ea", "#4a8fd4", "#14477e"]

SURFACE, INK, INK_2, INK_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8983", "#e3e2dd"

# Ordered by effect strength, so the eye lands on the result first.
PARAMS = [
    ("w_err", "Post-error bias"),
    ("v", "Drift rate"),
    ("a0", "Starting point"),
    ("w_corr", "Post-correct bias"),
    ("B", "Decision boundary"),
    ("tau", "Non-decision time"),
    ("p_lapse", "Lapse rate"),
]

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 11,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK_2, "axes.linewidth": 0.9,
})


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_csv(os.path.join(FIT, "per_stage_contrasts_std.csv"))

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    offs = np.linspace(0.25, -0.25, len(STAGES))

    for si, ((skey, sname), off) in enumerate(zip(STAGES, offs)):
        c = RAMP[si]
        for pi, (pkey, _lab) in enumerate(PARAMS):
            r = df[(df.param == pkey) & (df.stage == skey)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = pi + off
            sig = bool(r["excludes_zero"])
            ax.plot([r["lo95"], r["hi95"]], [y, y], color=c, lw=2.4,
                    solid_capstyle="round", zorder=3, alpha=1.0 if sig else 0.5)
            ax.plot([r["median"]], [y], marker="o", ms=9,
                    mfc=c if sig else SURFACE, mec=c, mew=1.9,
                    zorder=4, linestyle="none")

    ax.axvline(0, color=INK_MUTED, lw=1.1, ls=(0, (4, 3)), zorder=2)
    ax.set_yticks(range(len(PARAMS)))
    ax.set_yticklabels([lab for _k, lab in PARAMS], color=INK)
    ax.set_ylim(-0.65, len(PARAMS) - 0.35)
    ax.invert_yaxis()
    ax.set_xlabel("Shank3 − WT   (WT between-animal SD)", color=INK_2)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)

    handles = [Line2D([], [], color=RAMP[i], marker="o", ms=9, lw=2.4, mew=1.9,
                      mfc=RAMP[i], mec=RAMP[i], label=nm)
               for i, (_k, nm) in enumerate(STAGES)]
    handles.append(Line2D([], [], color=INK_MUTED, marker="o", ms=9, lw=0, mfc=SURFACE,
                          mec=INK_MUTED, mew=1.9, label="n.s."))
    ax.legend(handles=handles, loc="lower right", frameon=False, ncol=4,
              bbox_to_anchor=(1.01, 1.02), columnspacing=1.5, handletextpad=0.4)

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUTDIR, f"marmoset_grant.{ext}"), dpi=DPI,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote marmoset_grant.* to {OUTDIR}")


if __name__ == "__main__":
    main()
