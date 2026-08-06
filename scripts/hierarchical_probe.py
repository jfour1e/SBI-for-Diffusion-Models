#!/usr/bin/env python
"""Task 1 of HIERARCHICAL_PLAN.md: feasibility probe for the two-stage hierarchical model.

Answers two questions, on posteriors that are already on disk, before any new fitting:

1. Is the implied per-unit likelihood usable? The hierarchical model needs
   Lambda_i = inv(S_i) - inv(Sigma0) to be positive definite. A non-PD Lambda_i means the
   posterior is no narrower than the prior in some direction — the data did not constrain
   it — and the prior cannot be fully divided out for that unit. Reports the PD rate and
   the distribution of the fallback division fraction lam_i.

2. How Gaussian are the posteriors in unconstrained space? The plan approximates each
   q_i(z) by a Gaussian; this reports skew / excess kurtosis / a normality statistic per
   dimension so we know which dimensions the approximation strains.

All transforms, prior extraction, and the lam_i search come from
`sbi_for_diffusion_models.hierarchical` so there is exactly one implementation.

Usage
-----
    python scripts/hierarchical_probe.py
    OUTDIR=hierarchical/probe python scripts/hierarchical_probe.py
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from sbi_for_diffusion_models.hierarchical import (
    MARMOSET_SPEC,
    MOUSE_SPEC,
    raw_comparable,
    to_unconstrained,
    unconstrained_prior,
    unit_stats,
)
from sbi_for_diffusion_models.hierarchical.stage1 import EPS_FRAC

OUTDIR = os.environ.get("OUTDIR", "hierarchical/probe")
# (label, model_name, glob of posterior sample files)
SOURCES = [
    ("marmoset_cells", "lapse_noleak_ar",
     "group_outputs_ar_120k_anylen/animals/*/*/posterior_combined.npy"),
    ("marmoset_engaged", "lapse_noleak_ar",
     "group_outputs_engaged/animals/*/*/posterior_combined.npy"),
    ("human_subjects", "lapse_noleak_ar_human",
     "group_outputs_humans/subjects/*/posterior.npy"),
]


def gaussianity(z: np.ndarray) -> dict:
    """Per-dimension non-Gaussianity of one unit's unconstrained posterior."""
    out = {}
    for d in range(z.shape[1]):
        out[f"skew_{d}"] = float(stats.skew(z[:, d]))
        out[f"exkurt_{d}"] = float(stats.kurtosis(z[:, d]))
        try:
            out[f"normal_p_{d}"] = float(stats.normaltest(z[:, d]).pvalue)
        except Exception:
            out[f"normal_p_{d}"] = np.nan
    return out


def run_source(label: str, model_name: str, pattern: str) -> pd.DataFrame | None:
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[skip] {label}: no files matching {pattern}")
        return None
    prior = unconstrained_prior(model_name)
    names = list(prior.param_names)
    print(f"\n=== {label} ===")
    print(f"  model={model_name}  units={len(files)}  D={prior.n_dims}")
    print(f"  prior (unconstrained): {prior.describe()}")

    rows = []
    for f in files:
        theta = np.load(f)
        if theta.ndim != 2 or theta.shape[1] != prior.n_dims:
            print(f"  [warn] {f}: unexpected shape {theta.shape}, skipping")
            continue
        parts = f.split(os.sep)
        unit = "/".join(parts[-3:-1]) if len(parts) >= 3 else f
        # Both covariance estimators: `raw` is what the Task 1 numbers in
        # HIERARCHICAL_PLAN.md were measured with, `robust` is the current default.
        u = unit_stats(theta, prior, unit=unit, mode="adaptive", robust=False)
        u_rob = unit_stats(theta, prior, unit=unit, mode="adaptive", robust=True)

        r = dict(unit=unit, file=f, n_samples=u.n_samples,
                 lam=u.lam, pd=u.pd_full, min_eig=u.min_eig_full,
                 lam_robust=u_rob.lam, pd_robust=u_rob.pd_full,
                 n_trimmed=u_rob.n_trimmed)
        for d, nm in enumerate(names):
            r[f"var_ratio_{d}"] = float(u.meta["var_ratio"][d])
            # How much the raw covariance is inflated by outlier draws in this dimension.
            r[f"var_inflation_{d}"] = float(u.S[d, d] / u_rob.S[d, d])
        r.update(gaussianity(to_unconstrained(theta, prior.kinds)))
        rows.append(r)

    df = pd.DataFrame(rows)
    n = len(df)

    print(f"  Lambda = inv(S) - inv(Sigma0) positive definite:")
    print(f"    raw covariance:    {int(df['pd'].sum())}/{n} ({df['pd'].mean():.1%})")
    print(f"    robust covariance: {int(df['pd_robust'].sum())}/{n} "
          f"({df['pd_robust'].mean():.1%})   <- current default")
    print(f"  min eigenvalue (raw): median={df['min_eig'].median():.4g}  "
          f"5th pct={df['min_eig'].quantile(0.05):.4g}  min={df['min_eig'].min():.4g}")
    print(f"  adaptive division fraction lam (floor eps_frac={EPS_FRAC:g}):")
    for col, tag in (("lam", "raw   "), ("lam_robust", "robust")):
        print(f"    {tag} median={df[col].median():.3f}  "
              f"10th={df[col].quantile(0.10):.3f}  min={df[col].min():.3f}  "
              f"units with lam<1: {int((df[col] < 0.999).sum())}")
    print(f"  samples trimmed by robust estimation: "
          f"median={df['n_trimmed'].median():.0f} of {int(df['n_samples'].median())}")

    print(f"\n  per-dimension posterior/prior variance ratio "
          f"(>=1 = prior not improved on):")
    for d, nm in enumerate(names):
        vr = df[f"var_ratio_{d}"]
        print(f"    {nm:8s} median={vr.median():6.3f}  "
              f"90th={vr.quantile(0.9):6.3f}  max={vr.max():7.3f}  "
              f"frac>=1: {(vr >= 1).mean():.1%}")

    print(f"\n  Gaussianity in unconstrained space:")
    for d, nm in enumerate(names):
        sk = df[f"skew_{d}"].abs()
        ek = df[f"exkurt_{d}"].abs()
        frac_rej = (df[f"normal_p_{d}"] < 0.05).mean()
        print(f"    {nm:8s} |skew| median={sk.median():.3f} 90th={sk.quantile(0.9):.3f}"
              f"   |exkurt| median={ek.median():.3f} 90th={ek.quantile(0.9):.3f}"
              f"   normality rejected: {frac_rej:.1%}")

    print(f"\n  variance inflation from outlier draws (raw / robust):")
    for d, nm in enumerate(names):
        vi = df[f"var_inflation_{d}"]
        print(f"    {nm:8s} median={vi.median():6.3f}  90th={vi.quantile(0.9):6.3f}  "
              f"max={vi.max():7.2f}  frac>1.25: {(vi > 1.25).mean():.1%}")

    os.makedirs(OUTDIR, exist_ok=True)
    df.to_csv(os.path.join(OUTDIR, f"probe_{label}.csv"), index=False)

    summary = dict(
        label=label, model_name=model_name, n_units=int(n), n_dims=int(prior.n_dims),
        param_names=names,
        prior_loc=list(prior.loc), prior_scale=list(prior.scale),
        prior_kinds=list(prior.kinds),
        eps_frac=EPS_FRAC,
        frac_pd=float(df["pd"].mean()),
        frac_pd_robust=float(df["pd_robust"].mean()),
        min_eig_median=float(df["min_eig"].median()),
        min_eig_p05=float(df["min_eig"].quantile(0.05)),
        lam_median=float(df["lam"].median()),
        lam_p10=float(df["lam"].quantile(0.10)),
        lam_min=float(df["lam"].min()),
        n_lam_below_1=int((df["lam"] < 0.999).sum()),
        lam_robust_median=float(df["lam_robust"].median()),
        lam_robust_p10=float(df["lam_robust"].quantile(0.10)),
        n_lam_robust_below_1=int((df["lam_robust"] < 0.999).sum()),
        var_inflation_median={nm: float(df[f"var_inflation_{d}"].median())
                              for d, nm in enumerate(names)},
        var_inflation_max={nm: float(df[f"var_inflation_{d}"].max())
                           for d, nm in enumerate(names)},
        var_ratio_median={nm: float(df[f"var_ratio_{d}"].median())
                          for d, nm in enumerate(names)},
        var_ratio_frac_ge1={nm: float((df[f"var_ratio_{d}"] >= 1).mean())
                            for d, nm in enumerate(names)},
        abs_skew_median={nm: float(df[f"skew_{d}"].abs().median())
                         for d, nm in enumerate(names)},
        exkurt_median={nm: float(df[f"exkurt_{d}"].median())
                       for d, nm in enumerate(names)},
        exkurt_p90={nm: float(df[f"exkurt_{d}"].quantile(0.90))
                    for d, nm in enumerate(names)},
        normality_rejected_frac={nm: float((df[f"normal_p_{d}"] < 0.05).mean())
                                 for d, nm in enumerate(names)},
    )
    with open(os.path.join(OUTDIR, f"probe_{label}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return df


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    verdicts = {}
    for label, model_name, pattern in SOURCES:
        df = run_source(label, model_name, pattern)
        if df is not None:
            verdicts[label] = dict(
                n=int(len(df)), frac_pd=float(df["pd"].mean()),
                frac_pd_robust=float(df["pd_robust"].mean()),
                lam_median=float(df["lam"].median()),
                lam_p10=float(df["lam"].quantile(0.10)),
                lam_robust_p10=float(df["lam_robust"].quantile(0.10)),
            )

    print(f"\n=== portability check ===")
    differs = not raw_comparable(MARMOSET_SPEC, MOUSE_SPEC)
    print(f"  mouse prior differs from marmoset prior: {differs} "
          f"(must be True — raw cross-species z comparison with mice is invalid)")

    print(f"\n=== verdict ===")
    for label, v in verdicts.items():
        print(f"  {label:18s} n={v['n']:4d}  PD raw={v['frac_pd']:.1%} "
              f"robust={v['frac_pd_robust']:.1%}  "
              f"lam 10th: raw={v['lam_p10']:.2f} robust={v['lam_robust_p10']:.2f}")
    with open(os.path.join(OUTDIR, "verdict.json"), "w") as f:
        json.dump(dict(verdicts=verdicts, mouse_prior_differs=bool(differs),
                       eps_frac=EPS_FRAC), f, indent=2)
    print(f"\nWrote probe outputs to {OUTDIR}")


if __name__ == "__main__":
    main()
