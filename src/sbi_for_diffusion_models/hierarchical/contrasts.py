"""Group contrasts, variability contrasts, and shrinkage-corrected per-unit estimates.

Sign convention throughout: a contrast is `non-reference minus reference`, so positive means
the non-reference group (Shank3, ASD, PMS) is HIGHER. This matches the existing frequentist
scripts, which report Shank3 - WT, so the two analyses can be compared directly.

Everything here consumes posterior draws, so uncertainty propagates rather than being
recomputed from point estimates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .transforms import UnconstrainedPrior, to_constrained


def _summarise(draws: np.ndarray, prefix: str = "") -> dict:
    """Median, 95% credible interval, and the probability of being positive."""
    lo, med, hi = np.percentile(draws, [2.5, 50.0, 97.5])
    p_pos = float((draws > 0).mean())
    return {
        f"{prefix}median": float(med),
        f"{prefix}lo95": float(lo),
        f"{prefix}hi95": float(hi),
        f"{prefix}p_positive": p_pos,
        # Two-sided "probability of direction": how lopsided the posterior is, on a scale
        # where 0.5 is no evidence and 1.0 is all mass on one side.
        f"{prefix}p_direction": float(max(p_pos, 1.0 - p_pos)),
        f"{prefix}excludes_zero": bool((lo > 0) or (hi < 0)),
    }


def group_mean_contrasts(
    mu_group: np.ndarray,
    group_labels: list[str],
    reference: str,
    prior: UnconstrainedPrior,
    *,
    sigma_between: np.ndarray | None = None,
) -> pd.DataFrame:
    """Contrasts in group means, per parameter.

    mu_group      : (n_draws, n_groups, D) posterior draws
    sigma_between : (n_draws, n_groups, D), optional. When given, also reports the contrast
                    standardised by the reference group's between-unit SD — a hierarchical
                    analogue of Cohen's d, and the only form comparable across species whose
                    priors differ (see `spec.raw_comparable`).
    """
    if reference not in group_labels:
        raise ValueError(f"reference {reference!r} not among {group_labels}")
    ref = group_labels.index(reference)
    rows = []
    for gi, g in enumerate(group_labels):
        if gi == ref:
            continue
        for d, name in enumerate(prior.param_names):
            delta = mu_group[:, gi, d] - mu_group[:, ref, d]
            row = dict(group=g, reference=reference, param=name)
            row.update(_summarise(delta))
            row["mean_ref"] = float(np.median(mu_group[:, ref, d]))
            row["mean_group"] = float(np.median(mu_group[:, gi, d]))
            if sigma_between is not None:
                std = delta / sigma_between[:, ref, d]
                row.update(_summarise(std, prefix="std_"))
            rows.append(row)
    return pd.DataFrame(rows)


def variability_contrasts(
    sigma: np.ndarray,
    group_labels: list[str],
    reference: str,
    prior: UnconstrainedPrior,
    *,
    level: str = "between",
) -> pd.DataFrame:
    """Contrasts in variability: log sigma[group] - log sigma[reference].

    On the log scale so the contrast is a ratio and is symmetric. This is the "is the
    affected group more variable, not just different on average" claim.

    `level` names WHICH variance component: "between" is animal-to-animal (or
    subject-to-subject for humans), "within" is session-to-session inside an animal. The
    site used to be called `tau`, which collided with the model parameter `tau`
    (non-decision time) — hence `sigma_between` / `sigma_within` and a `level` column, so a
    row can never be ambiguous about which of the two it means.
    """
    ref = group_labels.index(reference)
    rows = []
    for gi, g in enumerate(group_labels):
        if gi == ref:
            continue
        for d, name in enumerate(prior.param_names):
            delta = np.log(sigma[:, gi, d]) - np.log(sigma[:, ref, d])
            row = dict(group=g, reference=reference, param=name, level=level,
                       quantity=f"log_sigma_{level}_ratio")
            row.update(_summarise(delta))
            row["sigma_ref"] = float(np.median(sigma[:, ref, d]))
            row["sigma_group"] = float(np.median(sigma[:, gi, d]))
            row["fold_change"] = float(np.exp(np.median(delta)))
            rows.append(row)
    return pd.DataFrame(rows)


def per_stage_contrasts(
    mu_group: np.ndarray,
    beta_gxs: np.ndarray,
    group_labels: list[str],
    stage_labels: list[str],
    reference: str,
    prior: UnconstrainedPrior,
) -> pd.DataFrame:
    """Group contrast at each stage: `Delta + beta_gxs[group, stage]`.

    mu_group : (n_draws, n_groups, D)
    beta_gxs : (n_draws, n_groups, n_stages, D), with the reference group's rows identically
               zero and each non-reference group's rows summing to zero over stages. Under
               that coding the stage-averaged per-stage contrast is exactly `Delta`, so the
               main effect and the per-stage effects are consistent by construction.
    """
    ref = group_labels.index(reference)
    if not np.allclose(beta_gxs[:, ref, :, :], 0.0):
        raise ValueError(
            "beta_gxs is not zero for the reference group — the treatment coding is wrong, "
            "so the per-stage contrasts would double-count the group main effect."
        )
    rows = []
    for gi, g in enumerate(group_labels):
        if gi == ref:
            continue
        delta = mu_group[:, gi, :] - mu_group[:, ref, :]          # (n_draws, D)
        for si, s in enumerate(stage_labels):
            at_stage = delta + beta_gxs[:, gi, si, :] - beta_gxs[:, ref, si, :]
            for d, name in enumerate(prior.param_names):
                row = dict(group=g, reference=reference, stage=s, param=name,
                           quantity="per_stage_group_contrast")
                row.update(_summarise(at_stage[:, d]))
                rows.append(row)
    return pd.DataFrame(rows)


def covariate_effects(
    beta_cov: np.ndarray, covariate_names: list[str], prior: UnconstrainedPrior
) -> pd.DataFrame:
    """Session-level covariate effects, e.g. `beta_eng`. beta_cov is (n_draws, K, D)."""
    rows = []
    for k, cname in enumerate(covariate_names):
        for d, name in enumerate(prior.param_names):
            row = dict(covariate=cname, param=name, quantity="covariate_effect")
            row.update(_summarise(beta_cov[:, k, d]))
            rows.append(row)
    return pd.DataFrame(rows)


def animal_estimates(
    mu_animal: np.ndarray,
    animal_labels: list[str],
    animal_group_idx: np.ndarray,
    group_labels: list[str],
    prior: UnconstrainedPrior,
    *,
    raw: np.ndarray | None = None,
) -> pd.DataFrame:
    """Shrinkage-corrected per-animal estimates from the three-level fit.

    `mu_animal` (n_draws, A, D) is sampled directly here — unlike the two-level case, where
    the per-unit latent had to be reconstructed by its Gaussian conditional. `raw` (A, D) is
    the unpooled per-animal mean of that animal's session `m_tilde`s, for the shrinkage
    figure; the difference between the two is the whole point of the hierarchy.
    """
    rows = []
    for a, name in enumerate(animal_labels):
        row = dict(animal=name, group=group_labels[int(animal_group_idx[a])])
        for d, p in enumerate(prior.param_names):
            draws = mu_animal[:, a, d]
            row[f"{p}_shrunk"] = float(np.median(draws))
            row[f"{p}_shrunk_sd"] = float(np.std(draws))
            row[f"{p}_lo95"] = float(np.percentile(draws, 2.5))
            row[f"{p}_hi95"] = float(np.percentile(draws, 97.5))
            if raw is not None:
                row[f"{p}_raw"] = float(raw[a, d])
                row[f"{p}_shift"] = float(np.median(draws) - raw[a, d])
        rows.append(row)
    return pd.DataFrame(rows)


def group_means_natural(
    mu_group: np.ndarray, group_labels: list[str], prior: UnconstrainedPrior
) -> pd.DataFrame:
    """Group-level typical parameter values in natural units.

    The transform is nonlinear, so this pushes the DRAWS through it and then summarises —
    never the other way round. Because `sigmoid`/`exp` are monotone, the reported median is
    exactly the median of the natural-space quantity; the mean would not be.
    """
    rows = []
    n_draws, n_groups, D = mu_group.shape
    for gi, g in enumerate(group_labels):
        nat = to_constrained(mu_group[:, gi, :], prior.kinds)   # (n_draws, D)
        for d, name in enumerate(prior.param_names):
            lo, med, hi = np.percentile(nat[:, d], [2.5, 50.0, 97.5])
            rows.append(dict(group=g, param=name, median=float(med),
                             lo95=float(lo), hi95=float(hi),
                             note="median of the natural-space group level"))
    return pd.DataFrame(rows)


def shrinkage_estimates(
    m_obs: np.ndarray,
    S_obs: np.ndarray,
    group_idx: np.ndarray,
    mu_group: np.ndarray,
    sigma_between: np.ndarray,
    L_corr: np.ndarray | None,
    prior: UnconstrainedPrior,
    *,
    unit_names: list[str] | None = None,
    n_draws: int = 400,
    seed: int = 0,
) -> pd.DataFrame:
    """Partial-pooled per-unit estimates.

    The per-unit latent `z_j` was marginalised out of the model, so it is recovered here by
    its exact Gaussian conditional given each posterior draw of the population parameters:

        V = inv( inv(S_j) + inv(Sigma_b) )
        m = V @ ( inv(S_j) @ m_tilde_j + inv(Sigma_b) @ mu_group )

    Averaging over draws gives a proper posterior for `z_j` (a mixture of Gaussians), so the
    reported SD includes population uncertainty rather than conditioning on a point estimate.
    """
    rng = np.random.default_rng(seed)
    total = mu_group.shape[0]
    take = rng.choice(total, size=min(n_draws, total), replace=False)
    N, D = m_obs.shape

    # Accumulate mean and second moment of z_j across draws (law of total variance).
    acc_m = np.zeros((N, D))
    acc_m2 = np.zeros((N, D))
    acc_v = np.zeros((N, D))

    S_inv = np.linalg.inv(S_obs)                                    # (N, D, D)

    for s in take:
        if L_corr is not None:
            Lc = L_corr[s]
        else:
            Lc = np.eye(D)
        for gi in range(mu_group.shape[1]):
            sel = group_idx == gi
            if not sel.any():
                continue
            Lg = sigma_between[s, gi][:, None] * Lc
            Sigma_b = Lg @ Lg.T
            Pb = np.linalg.inv(Sigma_b)
            Pb_mu = Pb @ mu_group[s, gi]

            P = S_inv[sel] + Pb                                     # (n_sel, D, D)
            V = np.linalg.inv(P)
            rhs = np.einsum("nij,nj->ni", S_inv[sel], m_obs[sel]) + Pb_mu
            m = np.einsum("nij,nj->ni", V, rhs)

            acc_m[sel] += m
            acc_m2[sel] += m ** 2
            acc_v[sel] += np.diagonal(V, axis1=1, axis2=2)

    k = len(take)
    mean_z = acc_m / k
    # Total variance = mean of within-draw variances + variance of the draw-wise means.
    var_z = acc_v / k + (acc_m2 / k - mean_z ** 2)

    names = unit_names or [str(i) for i in range(N)]
    rows = []
    for j in range(N):
        row = dict(unit=names[j], group_idx=int(group_idx[j]))
        for d, name in enumerate(prior.param_names):
            row[f"{name}_raw"] = float(m_obs[j, d])
            row[f"{name}_raw_sd"] = float(np.sqrt(S_obs[j, d, d]))
            row[f"{name}_shrunk"] = float(mean_z[j, d])
            row[f"{name}_shrunk_sd"] = float(np.sqrt(max(var_z[j, d], 0.0)))
            denom = np.sqrt(S_obs[j, d, d])
            row[f"{name}_shift_sd"] = float((mean_z[j, d] - m_obs[j, d]) / denom) if denom > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def alignment(
    delta_a: np.ndarray, delta_b: np.ndarray, prior: UnconstrainedPrior, *, seed: int = 0
) -> dict:
    """Posterior over the alignment between two contrast vectors.

    `delta_a`, `delta_b` are (n_draws_a, D) and (n_draws_b, D) posterior draws of a group
    contrast — e.g. marmoset Shank3-WT and human PMS-TD. Because both are posteriors, the
    cosine similarity gets a posterior too rather than a single number. Draws are paired by
    independent resampling, which is correct since the two fits are independent.

    Also reports per-dimension sign agreement. Only meaningful when the two species share an
    unconstrained scale — guard with `spec.require_raw_comparable` before calling.
    """
    rng = np.random.default_rng(seed)
    n = min(len(delta_a), len(delta_b))
    a = delta_a[rng.choice(len(delta_a), n, replace=False)]
    b = delta_b[rng.choice(len(delta_b), n, replace=False)]

    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    ok = (na > 0) & (nb > 0)
    cos = np.full(n, np.nan)
    cos[ok] = (a[ok] * b[ok]).sum(axis=1) / (na[ok] * nb[ok])
    cos = cos[np.isfinite(cos)]

    out = {"n_paired_draws": int(len(cos))}
    out.update(_summarise(cos, prefix="cosine_"))
    out["sign_agreement"] = {
        name: float((np.sign(a[:, d]) == np.sign(b[:, d])).mean())
        for d, name in enumerate(prior.param_names)
    }
    return out
