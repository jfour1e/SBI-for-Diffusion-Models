"""Group contrasts on derived parameter combinations (e.g. log(v*B), log(B/v)) from
stage-2 posterior draws, plus a joint Mahalanobis test of the contrast vector.

Contrasts are linear in the unconstrained coordinates
z = (logit a0, log v, log B, logit tau, logit p_lapse, w_corr, w_err).

Outputs (OUTDIR): derived_contrasts.csv, joint_contrast_tests.csv

Usage: PYTHONPATH=src .venv/bin/python scripts/derived_contrasts.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

OUTDIR = os.environ.get("OUTDIR", "hierarchical/behaviour_vs_params")
# `*_6d` arms: fits with p_lapse dropped.
FITS = {
    "human": os.environ.get("HUMAN_FIT", "hierarchical/human_v2ann_student_t"),
    "marmoset": os.environ.get("MARM_FIT", "hierarchical/marmoset_v2ann2_student_t"),
    "human_6d": "hierarchical/human_v2ann_6d",
    "marmoset_6d": "hierarchical/marmoset_v2ann2_6d",
}
STAGE1 = {
    "human": "group_outputs_humans_v2ann/all_subjects.csv",
    "marmoset": "group_outputs_sessions_v2ann2/all_sessions.csv",
    "human_6d": "group_outputs_humans_v2ann/all_subjects.csv",
    "marmoset_6d": "group_outputs_sessions_v2ann2/all_sessions.csv",
}
PARAMS = ["a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"]
JOINT = ["a0", "v", "B", "tau", "w_corr", "w_err"]
N_PERM = int(os.environ.get("N_PERM", "2000"))

# Derived quantities as weight vectors over the unconstrained coordinates.
DERIVED = {
    "log(v*B)":  {"v": 1.0, "B": 1.0},
    "log(B/v)":  {"B": 1.0, "v": -1.0},
    "log(v/B)":  {"v": 1.0, "B": -1.0},
    "log(v*B)_minus_logit_a0": {"v": 1.0, "B": 1.0, "a0": -1.0},
    "w_corr_minus_w_err": {"w_corr": 1.0, "w_err": -1.0},
}


def _summarise(draws: np.ndarray) -> dict:
    lo, med, hi = np.percentile(draws, [2.5, 50, 97.5])
    p_pos = float((draws > 0).mean())
    return dict(median=float(med), lo95=float(lo), hi95=float(hi),
                p_positive=p_pos, p_direction=float(max(p_pos, 1 - p_pos)),
                excludes_zero=bool(lo > 0 or hi < 0))


def _params_of(species: str) -> list[str]:
    """Parameter order for a fit (6-d arms have p_lapse removed)."""
    return [p for p in PARAMS if not (species.endswith("_6d") and p == "p_lapse")]


def contrast_draws(species: str) -> dict[tuple[str, str], np.ndarray]:
    """Returns ({(group, stage): (n_draws, D) contrast draws}, labels, ref); stage "MARGINAL" = no stage term."""
    import arviz as az
    t = az.from_netcdf(os.path.join(FITS[species], "trace.nc"))
    post = t.posterior
    mu = post["mu_group"].values.reshape(-1, *post["mu_group"].shape[2:])   # (S, G, D)
    man = pd.read_json(os.path.join(FITS[species], "manifest.json"), typ="series")
    labels = list(man["group_labels"])
    ref = man["reference_group"]
    ri = labels.index(ref)
    out = {}
    for gi, g in enumerate(labels):
        if gi == ri:
            continue
        out[(g, "MARGINAL")] = mu[:, gi, :] - mu[:, ri, :]
    if "beta_gxs" in post:
        bg = post["beta_gxs"].values.reshape(-1, *post["beta_gxs"].shape[2:])  # (S,G,St,D)
        stages = list(man["stage_labels"])
        for gi, g in enumerate(labels):
            if gi == ri:
                continue
            for si, s in enumerate(stages):
                out[(g, s)] = (mu[:, gi, :] - mu[:, ri, :]
                               + bg[:, gi, si, :] - bg[:, ri, si, :])
    return out, labels, ref


def joint_test(D: np.ndarray, idx: list[int]) -> dict:
    """Mahalanobis distance of 0 from the posterior of the contrast vector.

    `frac_draws_outside`: fraction of draws further from the posterior mean than 0 is.
    """
    X = D[:, idx]
    mean = X.mean(axis=0)
    C = np.cov(X, rowvar=False)
    Ci = np.linalg.pinv(C)
    d2_zero = float(mean @ Ci @ mean)
    dev = X - mean
    d2_draws = np.einsum("ij,jk,ik->i", dev, Ci, dev)
    frac = float((d2_draws > d2_zero).mean())
    k = len(idx)
    u = Ci @ mean
    nrm = np.linalg.norm(u)
    u = u / nrm if nrm > 0 else u
    proj = X @ u
    return dict(k=k, mahalanobis_d2=d2_zero,
                p_joint_chi2=float(stats.chi2.sf(d2_zero, k)),
                frac_draws_outside=frac,
                joint_excludes_zero_95=bool(frac < 0.05),
                **{f"best_dir_{p}": float(u[i]) for i, p in
                   enumerate([JOINT[j] for j in range(len(idx))])},
                **{f"bestproj_{k2}": v for k2, v in _summarise(proj).items()})


def lda_direction(species: str, group: str, ref: str) -> np.ndarray | None:
    """Fisher discriminant on per-unit stage-1 point estimates in z-space; unit vector over JOINT."""
    from sbi_for_diffusion_models.hierarchical.transforms import to_unconstrained, \
        unconstrained_prior
    from sbi_for_diffusion_models.hierarchical.spec import spec_for
    d = pd.read_csv(STAGE1[species])
    d = d[d.group.isin([ref, group])]
    prior = spec_for(species.replace("_6d", "")).prior()
    kinds = [prior.kinds[prior.param_names.index(p)] for p in JOINT]
    Z = to_unconstrained(d[JOINT].to_numpy(float), kinds)
    y = (d.group.to_numpy() == group)
    if y.sum() < 2 or (~y).sum() < 2:
        return None
    m = Z[y].mean(0) - Z[~y].mean(0)
    Sw = np.cov(Z[y], rowvar=False) * (y.sum() - 1) + np.cov(Z[~y], rowvar=False) * ((~y).sum() - 1)
    Sw /= (len(Z) - 2)
    w = np.linalg.pinv(Sw) @ m
    return w / np.linalg.norm(w)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    rows, jrows = [], []
    for species in ("human", "marmoset", "human_6d", "marmoset_6d"):
        draws, labels, ref = contrast_draws(species)
        names_here = _params_of(species)
        idx = [names_here.index(p) for p in JOINT]
        for (grp, stage), D in draws.items():
            for p in names_here:
                rows.append(dict(species=species, stage=stage, group=grp, reference=ref,
                                 quantity=p, kind="single",
                                 **_summarise(D[:, names_here.index(p)])))
            for name, w in DERIVED.items():
                vec = np.zeros(len(names_here))
                for p, c in w.items():
                    vec[names_here.index(p)] = c
                rows.append(dict(species=species, stage=stage, group=grp, reference=ref,
                                 quantity=name, kind="derived", **_summarise(D @ vec)))
            jt = joint_test(D, idx)
            u = lda_direction(species, grp, ref)
            if u is not None:
                proj = D[:, idx] @ u
                jt.update({f"lda_dir_{p}": float(u[i]) for i, p in enumerate(JOINT)})
                jt.update({f"ldaproj_{k}": v for k, v in _summarise(proj).items()})
            jrows.append(dict(species=species, stage=stage, group=grp, reference=ref, **jt))
    pd.DataFrame(rows).to_csv(os.path.join(OUTDIR, "derived_contrasts.csv"), index=False)
    pd.DataFrame(jrows).to_csv(os.path.join(OUTDIR, "joint_contrast_tests.csv"), index=False)
    print(f"wrote {OUTDIR}/derived_contrasts.csv and joint_contrast_tests.csv")


if __name__ == "__main__":
    main()
