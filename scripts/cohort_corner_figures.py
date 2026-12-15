#!/usr/bin/env python
"""Corner plots for a cohort NPE real-data fit.

<name>_corner_population: joint posterior of each group's typical-subject parameters (natural units),
50% and 95% regions. <name>_corner_contrast: joint posterior of the group differences vs REF
(standardized unconstrained units). <name>_corner_individuals: per-subject / per-animal posterior
medians with 1-SD posterior covariance ellipses. p_lapse is not plotted.

Usage:
  .venv/bin/python scripts/cohort_corner_figures.py --real-dir cohort_npe_runs/ens_varn_t50_h147/real \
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
from matplotlib.patches import Ellipse
from scipy.stats import gaussian_kde

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_posterior_figures import _density, _save, _style  # noqa: E402
from model_param_figures import GROUP_COLOR, INK, PARAM_LABEL, PARAMS, SURFACE  # noqa: E402

from sbi_for_diffusion_models.hierarchical.transforms import to_constrained, unconstrained_prior  # noqa: E402
from sbi_for_diffusion_models.provenance import file_provenance  # noqa: E402

MASS = (0.95, 0.5)
N_KDE = 4000
GRID = 70


def _contour(ax, x, y, color) -> None:
    xy = np.vstack([x[:N_KDE], y[:N_KDE]])
    kde = gaussian_kde(xy)
    pad = [0.15 * np.ptp(v) for v in xy]
    gx = np.linspace(xy[0].min() - pad[0], xy[0].max() + pad[0], GRID)
    gy = np.linspace(xy[1].min() - pad[1], xy[1].max() + pad[1], GRID)
    z = kde(np.vstack([a.ravel() for a in np.meshgrid(gx, gy)])).reshape(GRID, GRID)
    at_samples = np.sort(kde(xy))
    levels = [at_samples[int((1 - q) * len(at_samples))] for q in MASS]
    ax.contourf(gx, gy, z, levels=[levels[1], z.max() * 1.01], colors=[color], alpha=0.30)
    ax.contour(gx, gy, z, levels=levels, colors=[color], linewidths=[0.7, 1.1])


def _ellipse(ax, x, y, color) -> None:
    w, v = np.linalg.eigh(np.cov(x, y))
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax.add_patch(Ellipse((np.median(x), np.median(y)), 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0]), angle=ang,
                         facecolor="none", edgecolor=color, linewidth=0.4, alpha=0.45))


def _grid(labels):
    n = len(labels)
    fig, axes = plt.subplots(n, n, figsize=(1.75 * n, 1.75 * n), facecolor=SURFACE)
    for r in range(n):
        for c in range(n):
            ax = axes[r, c]
            if c > r:
                ax.axis("off")
                continue
            _style(ax)
            ax.tick_params(labelsize=6)
            ax.locator_params(nbins=4)
            if r == c:
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
            if r < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[c], color=INK, fontsize=8)
            if c > 0 or r == 0:
                if r != c:
                    ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[r], color=INK, fontsize=8)
    return fig, axes


def _finish(fig, axes, handles, out, stem) -> None:
    n = axes.shape[0]
    for c in range(n):
        lim = axes[c, c].get_xlim()
        for r in range(c, n):
            axes[r, c].set_xlim(lim)
        for cc in range(c):
            axes[c, cc].set_ylim(lim)
    fig.tight_layout(h_pad=0.3, w_pad=0.3)
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(0.95, 0.93))
    _save(fig, out, stem)


def _handles(labels_colors):
    return [plt.Line2D([], [], color=c, linewidth=1.5, label=l) for l, c in labels_colors]


def joint_figure(samples, colors, labels, axis_labels, out, stem, zero=False) -> None:
    """samples: (S, K, D) for K overlaid distributions."""
    D = samples.shape[-1]
    fig, axes = _grid(axis_labels)
    for k, color in enumerate(colors):
        for r in range(D):
            _density(axes[r, r], samples[:, k, r], color)
            for c in range(r):
                _contour(axes[r, c], samples[:, k, c], samples[:, k, r], color)
    if zero:
        for r in range(D):
            axes[r, r].axvline(0, color=INK, linewidth=0.7, linestyle=":")
            for c in range(r):
                axes[r, c].axvline(0, color=INK, linewidth=0.7, linestyle=":")
                axes[r, c].axhline(0, color=INK, linewidth=0.7, linestyle=":")
    _finish(fig, axes, _handles(zip(labels, colors)), out, stem)


def individuals_figure(theta, grps, groups, axis_labels, out, stem) -> None:
    """theta: (S, n, D) natural units."""
    D = theta.shape[-1]
    med = np.median(theta, 0)
    fig, axes = _grid(axis_labels)
    for g in groups:
        idx = [i for i, x in enumerate(grps) if x == g]
        color = GROUP_COLOR[g]
        for r in range(D):
            _density(axes[r, r], med[idx, r], color)
            for c in range(r):
                for i in idx:
                    _ellipse(axes[r, c], theta[:, i, c], theta[:, i, r], color)
                axes[r, c].plot(med[idx, c], med[idx, r], "o", color=color, markersize=1.8, alpha=0.9)
    for r in range(D):
        lo, hi = np.percentile(theta[:, :, r], [0.5, 99.5])
        axes[r, r].set_xlim(lo, hi)
    _finish(fig, axes, _handles((f"{g} (n = {grps.count(g)})", GROUP_COLOR[g]) for g in groups), out, stem)


def _corr_table(title, x, names) -> None:
    c = np.corrcoef(x, rowvar=False)
    print(title)
    print("        " + " ".join(f"{n:>7}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:>7} " + " ".join(f"{c[i, j]:7.2f}" for j in range(len(names))))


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
    names = list(prior.param_names)
    cols = [names.index(p) for p in PARAMS]
    with open(os.path.join(a.real_dir, "manifest.json")) as f:
        groups = list(json.load(f)["groups"])
    ref = groups.index(a.ref)
    G, D = len(groups), prior.n_dims
    post_path = os.path.join(a.real_dir, "posterior_real.npz")
    unit_path = os.path.join(a.real_dir, f"posterior_{a.level}_real.npz")

    m = np.load(post_path)["post"][:, : G * D].reshape(-1, G, D)
    m = m[np.random.default_rng(0).permutation(len(m))]
    theta = np.stack([to_constrained(prior.loc_arr + prior.scale_arr * m[:, g], prior.kinds) for g in range(G)], 1)
    nat = [PARAM_LABEL[p] for p in PARAMS]
    joint_figure(theta[:, :, cols], [GROUP_COLOR[g] for g in groups], groups, nat, a.out, f"{a.name}_corner_population")

    others = [g for g in range(G) if g != ref]
    delta = np.stack([m[:, g] - m[:, ref] for g in others], 1)[:, :, cols]
    joint_figure(delta, [GROUP_COLOR[groups[g]] for g in others], [f"{groups[g]} − {a.ref}" for g in others],
                 ["Δ " + PARAM_LABEL[p].split(" (")[0] for p in PARAMS], a.out, f"{a.name}_corner_contrast", zero=True)

    u = np.load(unit_path, allow_pickle=False)
    z, grps = u["z"], [str(g) for g in u["groups"]]
    th_u = to_constrained(z.reshape(-1, z.shape[-1]), prior.kinds).reshape(z.shape)[:, :, cols]
    individuals_figure(th_u, grps, groups, nat, a.out, f"{a.name}_corner_individuals")

    for k, g in enumerate(others):
        _corr_table(f"posterior correlation of contrasts {groups[g]} - {a.ref}", delta[:, k], PARAMS)
    zc = z[:, :, cols]
    _corr_table("within-unit posterior correlation (mean over units)", (zc - zc.mean(0)).reshape(-1, len(cols)), PARAMS)
    _corr_table("between-unit correlation of posterior means (unconstrained)", zc.mean(0), PARAMS)

    counts = {g: grps.count(g) for g in groups}
    unit = "animal" if a.level == "animals" else "subject"
    with open(os.path.join(a.out, f"{a.name}_corner_caption.txt"), "w") as f:
        f.write(f"{a.name}_corner_population: joint posterior of each group's typical-{unit} parameters (natural units); "
                f"filled region 50%, outer line 95% of posterior mass; diagonal, marginals. "
                f"{a.name}_corner_contrast: joint posterior of the group differences vs {a.ref} in standardized "
                f"unconstrained units, dotted lines at 0. {a.name}_corner_individuals: one point per {unit} at the "
                f"posterior median, ellipse = 1-SD posterior covariance; diagonal, distribution of medians. "
                f"n per group: {counts}. p_lapse not shown.\n")
    with open(os.path.join(a.out, f"{a.name}_corner_manifest.json"), "w") as f:
        json.dump({"real_dir": a.real_dir, "model": a.model, "ref": a.ref, "level": a.level, "groups": counts,
                   "inputs": [file_provenance(post_path, role="population_posterior"),
                              file_provenance(unit_path, role=f"{a.level}_posterior")]}, f, indent=1)
    print(f"wrote {a.out}/{a.name}_corner_population, _corner_contrast, _corner_individuals")


if __name__ == "__main__":
    main()
