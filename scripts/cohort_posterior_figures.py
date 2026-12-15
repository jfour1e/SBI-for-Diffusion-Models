#!/usr/bin/env python
"""Posterior figures for a cohort NPE real-data fit.

<name>_population: group typical-subject posteriors (natural units) and contrasts vs REF
(standardized unconstrained units). <name>_individuals: per-subject / per-animal posterior
median and 95% interval. p_lapse is not plotted.

Usage:
  .venv/bin/python scripts/cohort_posterior_figures.py --real-dir cohort_npe_runs/ens_varn_t50_h147/real \
      --model lapse_noleak_ar_human_v2 --ref TD --name human --out figures_posteriors
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_param_figures import AXIS, GROUP_COLOR, INK, PARAM_LABEL, PARAMS, SURFACE  # noqa: E402

from sbi_for_diffusion_models.hierarchical.transforms import to_constrained, unconstrained_prior  # noqa: E402
from sbi_for_diffusion_models.provenance import file_provenance  # noqa: E402

CI = (2.5, 97.5)


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK, labelsize=7)


def _density(ax, x: np.ndarray, color: str, label: str | None = None) -> None:
    lo, hi = np.percentile(x, [0.1, 99.9])
    grid = np.linspace(lo, hi, 300)
    y = gaussian_kde(x)(grid)
    ax.fill_between(grid, y, color=color, alpha=0.25, linewidth=0)
    ax.plot(grid, y, color=color, linewidth=1.2, label=label)


def _save(fig, out: str, stem: str) -> None:
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(out, f"{stem}.{ext}"), dpi=600, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def population_figure(post, prior, groups, ref, out, stem) -> None:
    names, D, G = list(prior.param_names), prior.n_dims, len(groups)
    m = post[:, : G * D].reshape(-1, G, D)
    theta = np.stack([to_constrained(prior.loc_arr + prior.scale_arr * m[:, g], prior.kinds) for g in range(G)], 1)
    others = [g for g in range(G) if g != ref]
    fig, axes = plt.subplots(2, len(PARAMS), figsize=(2.3 * len(PARAMS), 4.2), facecolor=SURFACE)
    for j, p in enumerate(PARAMS):
        d = names.index(p)
        ax = axes[0, j]
        for g, grp in enumerate(groups):
            _density(ax, theta[:, g, d], GROUP_COLOR[grp], grp)
        ax.set_xlabel(PARAM_LABEL[p], color=INK, fontsize=8)
        ax = axes[1, j]
        for g in others:
            _density(ax, m[:, g, d] - m[:, ref, d], GROUP_COLOR[groups[g]], f"{groups[g]} − {groups[ref]}")
        ax.axvline(0, color=INK, linewidth=0.8, linestyle=":")
        ax.set_xlabel("Δ " + PARAM_LABEL[p].split(" (")[0] + " (standardized)", color=INK, fontsize=8)
        for ax in axes[:, j]:
            _style(ax)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
    axes[0, 0].set_ylabel("posterior density", color=INK, fontsize=8)
    axes[1, 0].set_ylabel("posterior density", color=INK, fontsize=8)
    fig.tight_layout()
    for r in (0, 1):
        axes[r, -1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(fig, out, stem)


def individuals_figure(z, ids, grps, prior, groups, out, stem) -> None:
    names = list(prior.param_names)
    theta = to_constrained(z.reshape(-1, z.shape[-1]), prior.kinds).reshape(z.shape)
    med = np.median(theta, 0)
    lo, hi = np.percentile(theta, CI, axis=0)
    gi = np.array([groups.index(g) for g in grps])
    n = len(ids)
    label_ids = n <= 60
    fig, axes = plt.subplots(1, len(PARAMS), figsize=(2.3 * len(PARAMS), max(3.0, 0.16 * n if label_ids else 0.055 * n)),
                             sharey=label_ids, facecolor=SURFACE)
    for j, p in enumerate(PARAMS):
        d = names.index(p)
        order = np.lexsort((ids, gi)) if label_ids else np.lexsort((med[:, d], gi))
        ax = axes[j]
        y = np.arange(n)[::-1]
        for k, i in enumerate(order):
            c = GROUP_COLOR[grps[i]]
            ax.plot([lo[i, d], hi[i, d]], [y[k], y[k]], color=c, linewidth=0.8, alpha=0.7)
            ax.plot(med[i, d], y[k], "o", color=c, markersize=2.2)
        ax.set_xlabel(PARAM_LABEL[p], color=INK, fontsize=8)
        _style(ax)
        ax.set_ylim(-1, n)
        if label_ids and j == 0:
            ax.set_yticks(y)
            ax.set_yticklabels([str(ids[i]) for i in order], fontsize=6)
        elif not label_ids:
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
    handles = [plt.Line2D([], [], color=GROUP_COLOR[g], marker="o", markersize=3, linewidth=1,
                          label=f"{g} (n = {int((gi == k).sum())})") for k, g in enumerate(groups)]
    fig.tight_layout()
    fig.legend(handles=handles, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(groups))
    _save(fig, out, stem)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--level", default="units", choices=["units", "animals"])
    ap.add_argument("--out", default="figures_posteriors")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    prior = unconstrained_prior(a.model)
    with open(os.path.join(a.real_dir, "manifest.json")) as f:
        groups = list(json.load(f)["groups"])
    post_path = os.path.join(a.real_dir, "posterior_real.npz")
    unit_path = os.path.join(a.real_dir, f"posterior_{a.level}_real.npz")
    post = np.load(post_path)["post"]
    population_figure(post, prior, groups, groups.index(a.ref), a.out, f"{a.name}_population")
    u = np.load(unit_path, allow_pickle=False)
    grps = [str(g) for g in u["groups"]]
    individuals_figure(u["z"], np.array([str(i) for i in u["ids"]]), grps, prior, groups, a.out, f"{a.name}_individuals")

    counts = {g: grps.count(g) for g in groups}
    unit = "animal" if a.level == "animals" else "subject"
    with open(os.path.join(a.out, f"{a.name}_caption.txt"), "w") as f:
        f.write(f"{a.name}_population: top, posterior of each group's typical-{unit} parameter (natural units); "
                f"bottom, posterior of the group difference vs {a.ref} in standardized unconstrained units, dotted line at 0. "
                f"{a.name}_individuals: per-{unit} posterior median and 95% credible interval. "
                f"n per group: {counts}. p_lapse not shown.\n")
    with open(os.path.join(a.out, f"{a.name}_manifest.json"), "w") as f:
        json.dump({"real_dir": a.real_dir, "model": a.model, "ref": a.ref, "level": a.level, "groups": counts,
                   "inputs": [file_provenance(post_path, role="population_posterior"),
                              file_provenance(unit_path, role=f"{a.level}_posterior")]}, f, indent=1)
    print(f"wrote {a.out}/{a.name}_population and {a.name}_individuals")


if __name__ == "__main__":
    main()
