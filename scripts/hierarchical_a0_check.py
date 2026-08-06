#!/usr/bin/env python
"""Task 2 of HIERARCHICAL_PLAN.md: is marmoset `a0` bimodal, or merely heavy-tailed?

Task 1 found marmoset `a0` has median excess kurtosis 17.5 (90th percentile 197) in
unconstrained space, and confirmed it is not a transform artifact. That leaves two very
different possibilities:

  heavy-tailed  -> a Gaussian summary still centres on the right place; the approximation
                   overstates uncertainty a little and the group contrast survives.
  bimodal       -> the Gaussian mean sits in a valley the posterior actively disfavours,
                   so the `a0` contrast (and its variance components) are reporting a
                   value the data argue against, and no stage-2 diagnostic would catch it.

Method: for the worst-kurtosis units, fit 1- vs 2-component Gaussian mixtures to the
unconstrained `a0` marginal and compare BIC. When 2 components win, report the mode
separation and — the decision-relevant number — the mixture density at the Gaussian mean
relative to the density at the tallest mode. A low ratio means the Gaussian summary is
centred where the posterior has little mass.

Low-kurtosis marmoset units and the human units serve as controls: the method must call
those unimodal, or it is not discriminating anything.

Usage
-----
    python scripts/hierarchical_a0_check.py
    N_WORST=10 PARAM=a0 python scripts/hierarchical_a0_check.py
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

from sbi_for_diffusion_models.hierarchical import to_unconstrained, unconstrained_prior

OUTDIR = os.environ.get("OUTDIR", "hierarchical/probe")
PARAM = os.environ.get("PARAM", "a0")
N_WORST = int(os.environ.get("N_WORST", "10"))
N_CONTROL = int(os.environ.get("N_CONTROL", "10"))
SEED = int(os.environ.get("SEED", "0"))
# Below this density ratio, the Gaussian mean is judged to sit in a valley.
VALLEY_RATIO = float(os.environ.get("VALLEY_RATIO", "0.5"))

SOURCES = [
    ("marmoset_cells", "lapse_noleak_ar",
     "group_outputs_ar_120k_anylen/animals/*/*/posterior_combined.npy"),
    ("human_subjects", "lapse_noleak_ar_human",
     "group_outputs_humans/subjects/*/posterior.npy"),
]


def fit_mixture(x: np.ndarray, seed: int = SEED) -> dict:
    """1- vs 2-component GMM on a 1-D marginal, plus where the plain mean falls."""
    X = x.reshape(-1, 1)
    g1 = GaussianMixture(1, random_state=seed, n_init=2).fit(X)
    g2 = GaussianMixture(2, random_state=seed, n_init=5).fit(X)
    bic1, bic2 = g1.bic(X), g2.bic(X)

    means = np.sort(g2.means_.ravel())
    order = np.argsort(g2.means_.ravel())
    weights = g2.weights_[order]
    sds = np.sqrt(g2.covariances_.ravel()[order])
    sep = abs(means[1] - means[0]) / np.sqrt(np.mean(sds ** 2))

    # Density of the 2-component fit at the plain Gaussian mean, vs its tallest point.
    grid = np.linspace(x.min(), x.max(), 2001).reshape(-1, 1)
    dens = np.exp(g2.score_samples(grid))
    dens_at_mean = float(np.exp(g2.score_samples(np.array([[x.mean()]])))[0])
    ratio = dens_at_mean / float(dens.max()) if dens.max() > 0 else np.nan

    return dict(
        bic1=float(bic1), bic2=float(bic2), delta_bic=float(bic2 - bic1),
        two_component_preferred=bool(bic2 < bic1),
        mode_lo=float(means[0]), mode_hi=float(means[1]),
        weight_lo=float(weights[0]), weight_hi=float(weights[1]),
        separation=float(sep),
        mean=float(x.mean()),
        density_ratio_at_mean=float(ratio),
        mean_in_valley=bool(np.isfinite(ratio) and ratio < VALLEY_RATIO),
    )


def collect(label: str, model_name: str, pattern: str) -> pd.DataFrame | None:
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[skip] {label}: no files matching {pattern}")
        return None
    prior = unconstrained_prior(model_name)
    if PARAM not in prior.param_names:
        raise SystemExit(f"{PARAM!r} is not a parameter of {model_name}")
    d = prior.index_of(PARAM)

    rows = []
    for f in files:
        theta = np.load(f)
        if theta.ndim != 2 or theta.shape[1] != prior.n_dims:
            continue
        z = to_unconstrained(theta, prior.kinds)[:, d]
        rows.append(dict(
            label=label, file=f,
            unit="/".join(f.split(os.sep)[-3:-1]),
            exkurt=float(pd.Series(z).kurt()),  # Fisher excess kurtosis
        ))
    return pd.DataFrame(rows)


def analyse(df: pd.DataFrame, model_name: str, which: str) -> pd.DataFrame:
    prior = unconstrained_prior(model_name)
    d = prior.index_of(PARAM)
    out = []
    for r in df.itertuples():
        z = to_unconstrained(np.load(r.file), prior.kinds)[:, d]
        res = fit_mixture(z)
        res.update(unit=r.unit, file=r.file, exkurt=r.exkurt,
                   label=r.label, which=which)
        out.append(res)
    return pd.DataFrame(out)


def plot_marginals(rows: pd.DataFrame, model_name: str, title: str,
                   outpath: str) -> None:
    prior = unconstrained_prior(model_name)
    d = prior.index_of(PARAM)
    n = len(rows)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, rows.itertuples()):
        z = to_unconstrained(np.load(r.file), prior.kinds)[:, d]
        ax.hist(z, bins=60, color="steelblue", alpha=0.65, density=True)
        ax.axvline(r.mean, color="black", lw=1.6, label="Gaussian mean")
        ax.axvline(r.mode_lo, color="tomato", lw=1.0, ls="--")
        ax.axvline(r.mode_hi, color="tomato", lw=1.0, ls="--")
        flag = "BIMODAL" if r.two_component_preferred else "unimodal"
        valley = "  mean in valley" if r.mean_in_valley else ""
        ax.set_title(f"{r.unit}\nexkurt={r.exkurt:.1f}  {flag}{valley}", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_yticks([])
    for ax in axes[n:]:
        ax.set_visible(False)
    axes[0].legend(fontsize=6)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    all_res, verdict = [], {}

    for label, model_name, pattern in SOURCES:
        df = collect(label, model_name, pattern)
        if df is None or df.empty:
            continue
        df = df.sort_values("exkurt", ascending=False).reset_index(drop=True)
        worst = df.head(N_WORST)
        control = df.tail(N_CONTROL)

        res_worst = analyse(worst, model_name, "worst")
        res_control = analyse(control, model_name, "control")
        all_res += [res_worst, res_control]

        print(f"\n=== {label}: {PARAM} marginal, {len(df)} units ===")
        print(f"  excess kurtosis: median={df.exkurt.median():.2f}  "
              f"90th={df.exkurt.quantile(.9):.2f}  max={df.exkurt.max():.2f}")
        for which, res in (("worst", res_worst), ("control", res_control)):
            nb = int(res.two_component_preferred.sum())
            nv = int(res.mean_in_valley.sum())
            print(f"  {which:8s} n={len(res)}: 2-component preferred {nb}/{len(res)},  "
                  f"mean-in-valley {nv}/{len(res)},  "
                  f"median separation={res.separation.median():.2f} SD,  "
                  f"median density-at-mean/peak={res.density_ratio_at_mean.median():.3f}")

        plot_marginals(
            res_worst, model_name,
            f"{label}: {N_WORST} highest-kurtosis {PARAM} marginals (unconstrained)",
            os.path.join(OUTDIR, f"a0_check_{label}_worst.png"))
        plot_marginals(
            res_control, model_name,
            f"{label}: {N_CONTROL} lowest-kurtosis {PARAM} marginals (control)",
            os.path.join(OUTDIR, f"a0_check_{label}_control.png"))

        verdict[label] = dict(
            n_units=int(len(df)),
            exkurt_median=float(df.exkurt.median()),
            exkurt_p90=float(df.exkurt.quantile(0.9)),
            worst_n_bimodal=int(res_worst.two_component_preferred.sum()),
            worst_n_mean_in_valley=int(res_worst.mean_in_valley.sum()),
            worst_median_separation=float(res_worst.separation.median()),
            worst_median_density_ratio=float(res_worst.density_ratio_at_mean.median()),
            worst_min_density_ratio=float(res_worst.density_ratio_at_mean.min()),
            control_n_bimodal=int(res_control.two_component_preferred.sum()),
            control_n_mean_in_valley=int(res_control.mean_in_valley.sum()),
        )

    res = pd.concat(all_res, ignore_index=True)
    res.to_csv(os.path.join(OUTDIR, f"{PARAM}_bimodality.csv"), index=False)

    marm = verdict.get("marmoset_cells", {})
    n_valley = marm.get("worst_n_mean_in_valley", 0)
    answer = (
        "BIMODAL and consequential — the Gaussian mean lands in a low-density valley for "
        f"{n_valley}/{N_WORST} of the worst units. Do not report a0 from the Gaussian "
        "surrogate without the flow-surrogate check (validation step 4)."
        if n_valley >= max(2, N_WORST // 3) else
        "HEAVY-TAILED, not consequentially bimodal — the Gaussian mean stays in a "
        "high-density region even for the worst units, so a0 contrasts are usable with "
        "the caveat that their uncertainty is somewhat overstated."
    )
    verdict["answer"] = answer
    verdict["valley_ratio_threshold"] = VALLEY_RATIO
    with open(os.path.join(OUTDIR, f"{PARAM}_bimodality_verdict.json"), "w") as f:
        json.dump(verdict, f, indent=2)

    print(f"\n=== ANSWER for {PARAM} ===\n  {answer}")
    print(f"\nWrote {PARAM} bimodality outputs to {OUTDIR}")


if __name__ == "__main__":
    main()
