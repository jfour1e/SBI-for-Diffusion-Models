#!/usr/bin/env python
"""Forest plot of marmoset Shank3 - WT contrasts (Cohen's d) per condition, cohort NPE fits.

d = (m[Shank3] - m[WT]) / sigma_animal per posterior draw, in standardized unconstrained units
(sigma_animal is the between-animal SD, shared by both groups). Filled: equal-tailed CrI (--ci, default 95)
excludes 0.

    .venv/bin/python scripts/marmoset_contrast_figure.py
    .venv/bin/python scripts/marmoset_contrast_figure.py --ci 90
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from marmoset_grant_figure import RAMP, STAGES  # noqa: E402
from model_param_figures import AXIS, INK, SURFACE  # noqa: E402

from sbi_for_diffusion_models.provenance import file_provenance  # noqa: E402

plt.rcdefaults()

ROWS = [
    ("w_err", r"$w_{\mathrm{omission}}$"),
    ("v", r"$v$"),
    ("a0", r"$\alpha$"),
    ("w_corr", r"$w_{\mathrm{reward}}$"),
    ("B", r"$B$"),
    ("tau", r"$\tau$"),
    ("p_lapse", r"$p_{\mathrm{lapse}}$"),
]
NS_GREY = "#7f7f7f"


def cohens_d(real_dir: str, ci: float) -> tuple[pd.DataFrame, dict]:
    with open(os.path.join(real_dir, "manifest.json")) as f:
        man = json.load(f)
    groups = list(man["groups"])
    q = pd.read_csv(os.path.join(real_dir, "summary_phi.csv")).quantity
    names = [s.split(".", 1)[1] for s in q if s.startswith(f"mu[{groups[0]}].")]
    post = np.load(os.path.join(real_dir, "posterior_real.npz"))["post"]
    G, D = len(groups), len(names)
    m = post[:, : G * D].reshape(-1, G, D)
    sigma = np.exp(post[:, G * D: (G + 1) * D])
    d = (m[:, groups.index("Shank3")] - m[:, groups.index("WT")]) / sigma
    tail = (100 - ci) / 2
    lo, med, hi = np.percentile(d, [tail, 50, 100 - tail], axis=0)
    df = pd.DataFrame({"param": names, "d_median": med, "lo": lo, "hi": hi, "ci": ci,
                       "p_gt0": (d > 0).mean(0)})
    df["excludes_zero"] = (df.lo > 0) | (df.hi < 0)
    return df, man["groups"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="cohort_npe_runs/ens_marm3_all49")
    ap.add_argument("--out", default="figures_posteriors")
    ap.add_argument("--ci", type=float, default=95)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    if a.name is None:
        a.name = "marmoset_contrasts" if a.ci == 95 else f"marmoset_contrasts_ci{a.ci:g}"
    os.makedirs(a.out, exist_ok=True)

    tables, counts, inputs = [], {}, []
    for skey, sname in STAGES:
        real_dir = os.path.join(a.fit, f"real_{skey}")
        df, n = cohens_d(real_dir, a.ci)
        df.insert(0, "stage", skey)
        tables.append(df)
        counts[skey] = n
        inputs.append(file_provenance(os.path.join(real_dir, "posterior_real.npz"), role=f"posterior_{skey}"))
    res = pd.concat(tables, ignore_index=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 11,
    })

    fig, ax = plt.subplots(figsize=(6.4, 5.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    offsets = [0.24, 0.0, -0.24]

    for (skey, _), color, off in zip(STAGES, RAMP, offsets):
        for i, (pkey, _) in enumerate(ROWS):
            r = res[(res.stage == skey) & (res.param == pkey)].iloc[0]
            y = i + off
            sig = bool(r.excludes_zero)
            ax.plot([r.lo, r.hi], [y, y], color=color, lw=2.2, alpha=1 if sig else 0.45,
                    solid_capstyle="round", zorder=2)
            ax.plot(r.d_median, y, "o", ms=8.5, mew=1.8, mec=color,
                    mfc=color if sig else "white", zorder=3)

    ax.axvline(0, color=NS_GREY, lw=1, ls="--", zorder=1)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([lab for _, lab in ROWS], fontsize=15, color=INK)
    ax.set_ylim(-0.6, len(ROWS) - 0.4)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(axis="x", colors=INK, labelsize=10)
    ax.xaxis.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_xlabel("SHANK3 − WT (Cohen's $d$)", color=INK, fontsize=10.5)

    handles = [Line2D([], [], color=c, lw=2.2, marker="o", ms=8, mfc=c, mec=c, label=lab)
               for (_, lab), c in zip(STAGES, RAMP)]
    handles.append(Line2D([], [], lw=0, marker="o", ms=8, mfc="white", mec=NS_GREY, mew=1.8, label="n.s."))
    ax.legend(handles=handles, ncol=4, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0),
              handlelength=1.8, columnspacing=1.2, fontsize=10.5)

    fig.tight_layout()
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(a.out, f"{a.name}.{ext}"), dpi=600, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    res.to_csv(os.path.join(a.out, f"{a.name}_values.csv"), index=False)
    with open(os.path.join(a.out, f"{a.name}_caption.txt"), "w") as f:
        f.write("Shank3 - WT contrasts from the per-condition cohort NPE fits, as Cohen's d: group difference "
                "in standardized unconstrained units divided by the between-animal SD, per posterior draw. "
                f"Markers: posterior median; lines: {a.ci:g}% equal-tailed credible interval; filled: interval excludes 0. "
                "w_omission = w_err, w_reward = w_corr, alpha = a0. "
                f"Animals per condition: {counts}.\n")
    with open(os.path.join(a.out, f"{a.name}_manifest.json"), "w") as f:
        json.dump({"fit": a.fit, "ci": a.ci, "stages": [s for s, _ in STAGES], "groups": counts, "inputs": inputs}, f, indent=1)
    print(res.to_string(index=False))
    print(f"wrote {a.out}/{a.name}.*")


if __name__ == "__main__":
    main()
