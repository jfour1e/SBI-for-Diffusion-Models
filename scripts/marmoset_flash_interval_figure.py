#!/usr/bin/env python
"""Marmoset flash timing in the data vs the 0.25 s interval the model assumes.

  A  RT against the number of flashes shown before the response (median, IQR), with the RT window
     each count allows if flash j appears at j x interval: 0.25 s and 0.30 s
  B  marmoset RT histogram with lines every 0.25 s and every 0.30 s, each at its best-fitting offset
  C  % of trials whose RT lies in the window its flash count allows, against the assumed interval
     relative to the nominal one (marmoset 0.25 s, mouse 0.10 s as control)

Marmosets: ALLspecies_trials_FINAL.csv.gz, the fitted stages (70-30, 60-40, randomProb).
Mice: mouse_cohort_62.csv, stage 80-20.

Usage:
  .venv/bin/python scripts/marmoset_flash_interval_figure.py            (OUT_DIR default figures_flash_interval)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from prior_robustness_figures import INK, INK_2, INK_MUTED, SERIES, SURFACE  # noqa: E402
from sbi_for_diffusion_models.provenance import file_provenance  # noqa: E402

MARMOSET_CSV = os.path.join(ROOT, "ALLspecies_trials_FINAL.csv.gz")
MOUSE_CSV = os.path.join(ROOT, "mouse_cohort_62.csv")
MARMOSET_STAGES = ("70-30", "60-40", "randomProb")
MOUSE_STAGE = "80-20"
NOMINAL = {"marmoset": 0.25, "mouse": 0.10}
ALT = 0.30
BLUE, ORANGE = SERIES
K_MAX = 25
MM = 1 / 25.4


def load():
    cols = ["specie", "name", "stage", "rt", "flash_bins"]
    ma = pd.read_csv(MARMOSET_CSV, usecols=cols, low_memory=False)
    ma = ma[(ma.specie == "Marmoset") & ma.stage.isin(MARMOSET_STAGES)].dropna(subset=["rt", "flash_bins"])
    mo = pd.read_csv(MOUSE_CSV, usecols=["name", "stage_cat", "rt", "flash_bins"], low_memory=False)
    mo = mo[mo.stage_cat == MOUSE_STAGE].dropna(subset=["rt", "flash_bins"])
    return ma, mo


def consistent(rt: np.ndarray, k: np.ndarray, interval: float) -> float:
    """Fraction of trials with k * interval <= rt < (k + 1) * interval."""
    return float(np.mean((rt >= k * interval - 1e-9) & (rt < (k + 1) * interval + 1e-9)))


def best_offset(rt: np.ndarray, period: float) -> float:
    return float((np.angle(np.exp(2j * np.pi * rt / period).mean()) / (2 * np.pi) * period) % period)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2.5, width=0.6, colors=INK_2)


def letter(ax, s, x=-0.2, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom", ha="left")


def make_figure(ma, mo, out_base):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig = plt.figure(figsize=(180 * MM, 64 * MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.25, 0.95], wspace=0.42, hspace=0.12,
                          left=0.06, right=0.985, bottom=0.19, top=0.92)

    # A: RT vs flashes shown
    ax = fig.add_subplot(gs[:, 0])
    k_all, rt_all = ma.flash_bins.to_numpy().astype(int), ma.rt.to_numpy()
    ks = np.arange(int(k_all.min()), K_MAX + 1)
    for iv, col in ((NOMINAL["marmoset"], ORANGE), (ALT, BLUE)):
        ax.fill_between(ks, ks * iv, (ks + 1) * iv, step="mid", color=col, alpha=0.28, lw=0)
    q = np.array([np.quantile(rt_all[k_all == k], [0.25, 0.5, 0.75]) for k in ks])
    ax.vlines(ks, q[:, 0], q[:, 2], color=INK, lw=0.8)
    ax.plot(ks, q[:, 1], "o", ms=2.6, color=INK, mec="none")
    ax.text(K_MAX + 0.8, (K_MAX + 0.5) * NOMINAL["marmoset"], "0.25 s", color=ORANGE, fontsize=7, va="center")
    ax.text(K_MAX + 0.8, (K_MAX + 0.5) * ALT, "0.30 s", color=BLUE, fontsize=7, va="center")
    ax.set_xlim(0, K_MAX + 4.5)
    ax.set_ylim(0, None)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("Flashes shown before response")
    ax.set_ylabel("Response time (s)")
    style(ax)
    letter(ax, "A", x=-0.26)

    # B: RT clumps against the two grids
    x = rt_all[(rt_all > 0.4) & (rt_all < 3.0)]
    bins = np.arange(0.4, 3.0001, 0.02)
    axes_b = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
    for ax, (iv, col) in zip(axes_b, ((NOMINAL["marmoset"], ORANGE), (ALT, BLUE))):
        ax.hist(x, bins=bins, color=INK_MUTED, lw=0)
        off = best_offset(x, iv)
        for t in np.arange(off, 3.0, iv):
            if t > 0.4:
                ax.axvline(t, color=col, lw=0.9, alpha=0.9)
        ax.text(0.99, 0.93, f"every {iv:.2f} s", transform=ax.transAxes, color=col, fontsize=7, ha="right", va="top",
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2), zorder=6)
        ax.set_xlim(0.4, 3.0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        style(ax)
    axes_b[0].tick_params(labelbottom=False)
    axes_b[1].set_xlabel("Response time (s)")
    fig.text(axes_b[0].get_position().x0 - 0.012, 0.555, "Trials", rotation=90, fontsize=8, va="center", ha="right")
    letter(axes_b[0], "B", x=-0.08, y=1.12)

    # C: fraction of trials consistent with the flash count
    ax = fig.add_subplot(gs[:, 2])
    ratios = np.round(np.arange(0.88, 1.401, 0.005), 3)
    curves = {}
    for name, d, col, lw in (("marmoset", ma, INK, 1.2), ("mouse", mo, INK_MUTED, 1.2)):
        k, rt = d.flash_bins.to_numpy(), d.rt.to_numpy()
        y = np.array([consistent(rt, k, r * NOMINAL[name]) for r in ratios]) * 100
        curves[name] = y
        ax.plot(ratios, y, color=col, lw=lw)
    ax.axvline(1.0, color=ORANGE, lw=0.9, ls=(0, (3, 2)))
    i = int(np.argmax(curves["marmoset"]))
    ax.plot(ratios[i], curves["marmoset"][i], "o", ms=3.2, color=BLUE, mec="none", zorder=5)
    ax.text(ratios[i], curves["marmoset"][i] + 4, f"{ratios[i] * NOMINAL['marmoset']:.2f} s",
            color=BLUE, fontsize=7, va="bottom", ha="center")
    ax.text(1.03, 97, "mice", color=INK_MUTED, fontsize=7, va="top")
    ax.text(1.245, 66, "marmosets", color=INK, fontsize=7, va="center")
    ax.set_xlim(ratios[0], ratios[-1])
    ax.set_ylim(0, 104)
    ax.set_xlabel("Assumed interval (× nominal)")
    ax.set_ylabel("Trials consistent with count (%)")
    style(ax)
    letter(ax, "C", x=-0.3)

    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=600, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return {name: {"best_ratio": float(ratios[int(np.argmax(y))]), "best_interval_s":
                   float(ratios[int(np.argmax(y))] * NOMINAL[name]), "max_pct": float(y.max()),
                   "pct_at_nominal": float(y[int(np.argmin(abs(ratios - 1.0)))])} for name, y in curves.items()}


def caption(ma, mo, summary) -> str:
    sm, su = summary["marmoset"], summary["mouse"]
    return (
        "Marmoset flashes in the data arrive about every 0.3 s, not every 0.25 s as assumed in the model. "
        "Task rule: flash j appears at j x interval after trial start, so a trial on which k flashes were shown "
        "should end between k x interval and (k + 1) x interval. "
        f"Marmosets: {ma.name.nunique()} animals, {len(ma):,} trials from the fitted stages "
        f"({', '.join(MARMOSET_STAGES)}). "
        "(A) Response time against the number of flashes shown before the response (median and interquartile "
        "range across trials). Shaded steps: the window each count allows if flashes are 0.25 s apart (orange) or "
        "0.30 s apart (blue). "
        "(B) Marmoset response-time histogram (20 ms bins). Clumps are the times of the once-per-interval touch check; lines are drawn every "
        "0.25 s (top) and every 0.30 s (bottom), each at its best-fitting offset. "
        "(C) Percentage of trials whose response time falls in the window allowed by its flash count, as a function "
        "of the assumed interval relative to the nominal one (marmosets 0.25 s; mice 0.10 s, "
        f"{mo.name.nunique()} animals, {len(mo):,} trials, stage {MOUSE_STAGE}, as a control). "
        f"Mice: {su['pct_at_nominal']:.0f}% at the nominal 0.10 s. Marmosets: {sm['pct_at_nominal']:.0f}% at 0.25 s; "
        f"best {sm['best_interval_s']:.2f} s ({sm['max_pct']:.0f}%). No single interval fits every marmoset trial, "
        "which suggests the flash timing varied from trial to trial. Assumes flash_bins records the number of "
        "flashes shown before the response.\n")


def main() -> None:
    out_dir = os.environ.get("OUT_DIR", os.path.join(ROOT, "figures_flash_interval"))
    os.makedirs(out_dir, exist_ok=True)
    ma, mo = load()
    stem = os.path.join(out_dir, "marmoset_flash_interval")
    summary = make_figure(ma, mo, stem)
    with open(f"{stem}_caption.txt", "w") as f:
        f.write(caption(ma, mo, summary))
    with open(f"{stem}_manifest.json", "w") as f:
        json.dump({"inputs": [file_provenance(MARMOSET_CSV, role="marmoset_trials"),
                              file_provenance(MOUSE_CSV, role="mouse_trials")],
                   "marmoset_stages": MARMOSET_STAGES, "mouse_stage": MOUSE_STAGE,
                   "n_trials": {"marmoset": len(ma), "mouse": len(mo)},
                   "n_animals": {"marmoset": int(ma.name.nunique()), "mouse": int(mo.name.nunique())},
                   "summary": summary}, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"wrote {stem}.{{png,svg,pdf}}")


if __name__ == "__main__":
    main()
