#!/usr/bin/env python
"""Grant figures from a stage-2 fit.

Reads only the tidy contrast tables a fit writes, so the SAME script serves marmosets once
Tasks 4-5 land — nothing here is human-specific beyond the default paths.

Form: forest (interval) plots. The data's job is polarity plus magnitude with uncertainty
relative to a null, which is exactly what a forest plot encodes and what a bar chart would
misencode (bars imply a count from zero and hide the interval).

Colour: reference-palette categorical slots 1 and 2, unmodified, in fixed order. Group
identity is carried by colour AND marker shape AND vertical offset, so it never rests on
colour alone. Whether an interval excludes the null is a SEPARATE dimension, encoded by
marker fill (solid vs hollow) rather than by another hue.

Usage
-----
    python scripts/hierarchical_report.py
    FIT=hierarchical/human_robust COMPARE=hierarchical/human_normal \
        OUTDIR=hierarchical/figures python scripts/hierarchical_report.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIT = os.environ.get("FIT", "hierarchical/human_robust")
COMPARE = os.environ.get("COMPARE", "hierarchical/human_normal")
OUTDIR = os.environ.get("OUTDIR", "hierarchical/figures")
DPI = int(os.environ.get("DPI", "300"))
# Set to "" to omit. Default states the stage-2 SBC finding, because the group with the
# largest effects is also the group whose intervals SBC found least well calibrated.
CAVEAT = os.environ.get(
    "CAVEAT",
    "Stage-2 SBC on this model (96 replicates): PASS — 2/42 population scalars reject at "
    "alpha=0.05 vs 2.1\n"
    "expected, 0/42 by KS, and no directional bias in rank means. A power check "
    "(deliberately misspecified\n"
    "fit) rejects 26/42, so the test discriminates. The PMS rank non-uniformity seen earlier "
    "was specific to a\n"
    "Normal population and is absent here. PMS still rests on 10 subjects — read its "
    "magnitudes with that in mind.",
)

# --- reference palette, categorical slots in fixed order (light surface) ---------------
SERIES = ["#2a78d6", "#eb6834"]          # slot 1 blue, slot 2 orange
MARKERS = ["o", "^"]                      # secondary encoding of identity
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8983"
GRID = "#e3e2dd"

PARAM_ORDER = ["a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"]
PARAM_LABEL = {
    "a0": "$a_0$  start point",
    "v": "$v$  drift",
    "B": "$B$  boundary",
    "tau": r"$\tau$  non-decision t",
    "p_lapse": "$p_{lapse}$  lapse",
    "w_corr": "$w_{corr}$  post-correct",
    "w_err": "$w_{err}$  post-error",
}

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


def _style(ax, *, xlabel):
    """Recessive axes and grid; data is the only prominent ink."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel, color=INK_2)


def _forest(ax, df, groups, *, value, lo, hi, null, log=False, annotate=True):
    """One forest panel. `df` is indexed by (group, param)."""
    n_g = len(groups)
    offs = np.linspace(0.22, -0.22, n_g) if n_g > 1 else [0.0]
    for gi, g in enumerate(groups):
        color = SERIES[gi % len(SERIES)]
        marker = MARKERS[gi % len(MARKERS)]
        for pi, p in enumerate(PARAM_ORDER):
            row = df[(df.group == g) & (df.param == p)]
            if row.empty:
                continue
            r = row.iloc[0]
            y = pi + offs[gi]
            sig = bool(r["excludes_zero"])
            ax.plot([r[lo], r[hi]], [y, y], color=color, lw=2.0,
                    solid_capstyle="round", zorder=3, alpha=1.0 if sig else 0.55)
            ax.plot([r[value]], [y], marker=marker, ms=8,
                    mfc=color if sig else SURFACE, mec=color, mew=1.8,
                    zorder=4, alpha=1.0 if sig else 0.75, linestyle="none")
            # Selective direct labels: only where the interval clears the null.
            if annotate and sig:
                txt = f"{r[value]:.2f}" if not log else f"{r['fold_change']:.2f}×"
                ax.annotate(txt, (r[hi], y), xytext=(5, 0),
                            textcoords="offset points", va="center",
                            fontsize=7.6, color=INK_2)
    ax.axvline(null, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.set_yticks(range(len(PARAM_ORDER)))
    ax.set_ylim(-0.65, len(PARAM_ORDER) - 0.35)
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2, 4])
        ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    gmc = pd.read_csv(os.path.join(FIT, "group_mean_contrasts.csv"))
    vc = pd.read_csv(os.path.join(FIT, "variability_contrasts.csv"))
    man = json.load(open(os.path.join(FIT, "manifest.json")))
    counts = man["group_counts"]
    ref = man["reference_group"]
    groups = [g for g in man["group_labels"] if g != ref]

    # Variability panel plots the fold change, so its interval must be exponentiated too.
    vc = vc.copy()
    vc["fold_lo"] = np.exp(vc["lo95"])
    vc["fold_hi"] = np.exp(vc["hi95"])

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True,
                            gridspec_kw=dict(wspace=0.10))
    a, b = axes

    _forest(a, gmc, groups, value="median", lo="lo95", hi="hi95", null=0.0)
    a.set_yticklabels([PARAM_LABEL[p] for p in PARAM_ORDER], color=INK)
    a.set_title("A   Group mean vs %s" % ref, loc="left", color=INK, fontweight="bold")
    _style(a, xlabel="posterior contrast (unconstrained units)")

    _forest(b, vc, groups, value="fold_change", lo="fold_lo", hi="fold_hi",
            null=1.0, log=True)
    b.set_title("B   Between-subject variability vs %s" % ref, loc="left",
                color=INK, fontweight="bold")
    _style(b, xlabel="fold change in between-subject SD")

    handles = [
        Line2D([], [], color=SERIES[i % len(SERIES)], marker=MARKERS[i % len(MARKERS)],
               ms=8, lw=2.0, mew=1.8,
               label=f"{g} (n={counts.get(g, '?')})")
        for i, g in enumerate(groups)
    ]
    handles += [
        Line2D([], [], color=INK_MUTED, marker="o", ms=8, mfc=INK_MUTED,
               mec=INK_MUTED, lw=0, label="95% CrI excludes null"),
        Line2D([], [], color=INK_MUTED, marker="o", ms=8, mfc=SURFACE,
               mec=INK_MUTED, mew=1.8, lw=0, label="does not"),
    ]
    # Figure-level legend in a single row directly under the axes, so the caveat block below
    # it cannot collide with it (the two were overlapping when both were axes-anchored).
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075, 0.02),
               frameon=False, ncol=4, columnspacing=1.8, handletextpad=0.5)

    fig.text(0.005, 0.985,
             f"Hierarchical fit, {man['n_units']} subjects  ·  "
             f"{man['hyperparams']['pop_dist']} population  ·  "
             f"reference {ref} (n={counts.get(ref, '?')})  ·  "
             f"bars are 95% credible intervals",
             fontsize=7.4, color=INK_MUTED, va="top")

    # Calibration caveat belongs ON the figure, not only in the text: stage-2 SBC found the
    # smallest group's intervals are the least well calibrated, and that group carries the
    # largest effects here. A reader must not take its interval widths at face value.
    if CAVEAT:
        fig.text(0.005, -0.085, CAVEAT, fontsize=7.2, color=INK_MUTED, va="top",
                 linespacing=1.5)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUTDIR, f"human_contrasts.{ext}"),
                    dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    # ---- table view, so identity/values never depend on reading the chart ----
    tab = gmc[["group", "param", "median", "lo95", "hi95", "p_direction",
               "excludes_zero"]].copy()
    tab["quantity"] = "mean contrast"
    tab2 = vc[["group", "param", "fold_change", "fold_lo", "fold_hi", "p_direction",
               "excludes_zero"]].rename(
        columns={"fold_change": "median", "fold_lo": "lo95", "fold_hi": "hi95"})
    tab2["quantity"] = "variability fold change"
    out = pd.concat([tab, tab2], ignore_index=True)
    out["param"] = pd.Categorical(out["param"], PARAM_ORDER, ordered=True)
    out = out.sort_values(["quantity", "group", "param"])
    out.to_csv(os.path.join(OUTDIR, "human_contrasts_table.csv"), index=False)

    # ---- robustness figure: which conclusions depend on the population assumption ----
    if COMPARE and os.path.exists(os.path.join(COMPARE, "group_mean_contrasts.csv")):
        cg = pd.read_csv(os.path.join(COMPARE, "group_mean_contrasts.csv"))
        cman = json.load(open(os.path.join(COMPARE, "manifest.json")))
        fig2, ax2 = plt.subplots(figsize=(5.6, 3.9))
        merged = gmc.merge(cg, on=["group", "param"], suffixes=("_p", "_c"))
        for gi, g in enumerate(groups):
            color = SERIES[gi % len(SERIES)]
            sub = merged[merged.group == g]
            for _, r in sub.iterrows():
                pi = PARAM_ORDER.index(r["param"])
                y = pi + (0.20 if gi == 0 else -0.20)
                ax2.plot([r["median_c"], r["median_p"]], [y, y], color=color,
                         lw=1.2, alpha=0.5, zorder=3)
                ax2.plot([r["median_c"]], [y], marker="|", ms=9, color=color,
                         mew=1.6, zorder=4)
                ax2.plot([r["median_p"]], [y], marker=MARKERS[gi % len(MARKERS)],
                         ms=7, color=color,
                         mfc=color if r["excludes_zero_p"] else SURFACE,
                         mec=color, mew=1.6, zorder=5, linestyle="none")
        ax2.axvline(0.0, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax2.set_yticks(range(len(PARAM_ORDER)))
        ax2.set_yticklabels([PARAM_LABEL[p] for p in PARAM_ORDER], color=INK)
        ax2.set_ylim(-0.6, len(PARAM_ORDER) - 0.4)
        ax2.invert_yaxis()
        ax2.set_title("Sensitivity to the population distribution", loc="left",
                      color=INK, fontweight="bold")
        _style(ax2, xlabel="posterior median contrast")
        # Group identity needs its own legend entries here, with the marker shapes, so it is
        # never carried by colour alone.
        h2 = [
            Line2D([], [], color=SERIES[i % len(SERIES)],
                   marker=MARKERS[i % len(MARKERS)], ms=7, lw=0, mew=1.6,
                   mfc=SERIES[i % len(SERIES)], mec=SERIES[i % len(SERIES)],
                   label=f"{g} (n={counts.get(g, '?')})")
            for i, g in enumerate(groups)
        ] + [
            Line2D([], [], color=INK_MUTED, marker="|", ms=9, lw=0, mew=1.6,
                   label=f"{cman['hyperparams']['pop_dist']} population"),
            Line2D([], [], color=INK_MUTED, marker="o", ms=7, lw=0,
                   mfc=INK_MUTED, mec=INK_MUTED,
                   label=f"{man['hyperparams']['pop_dist']} (primary)"),
        ]
        ax2.legend(handles=h2, loc="lower left", frameon=False,
                   bbox_to_anchor=(0.0, -0.40), ncol=2, columnspacing=1.4)
        ax2.annotate("filled = 95% CrI excludes zero under the primary model",
                     xy=(0.0, -0.52), xycoords="axes fraction",
                     fontsize=7.2, color=INK_MUTED)
        for ext in ("png", "pdf", "svg"):
            fig2.savefig(os.path.join(OUTDIR, f"human_robustness.{ext}"),
                         dpi=DPI, bbox_inches="tight")
        plt.close(fig2)

    print(f"Wrote figures + table to {OUTDIR}")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
