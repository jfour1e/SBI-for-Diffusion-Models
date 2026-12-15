"""Stage-2 NumPyro models over stage-1 Gaussian summaries (m_tilde, S_tilde).

    two-level:    m_tilde_j ~ MVN( mu_group[g(j)]  , S_tilde_j + u_j * Sigma_between[g(j)] )
    three-level:  m_tilde_i ~ MVN( eta_i           , S_tilde_i + u_i * Sigma_within[g(i)]  )

with `eta_i = mu_animal[a(i)] + beta_stage[s(i)] + beta_gxs[g(i),s(i)] + beta_cov . x_i`
(+ `delta[a(i),s(i)]` with `animal_stage=True`) and `u` an optional scalar Student-t mixing weight. Hyperprior scales are relative to the
NPE prior scale `sigma0`.
"""
from __future__ import annotations

from functools import lru_cache

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

# Group means: N(mu0, KAPPA * sigma0).
KAPPA = 3.0
# Between-unit SD: log-normal with median SIGMA_MEDIAN_FRAC * sigma0.
SIGMA_MEDIAN_FRAC = 0.5
SIGMA_LOG_SD = 0.5
# Fixed effects (stage, group x stage, covariates): N(0, BETA_SCALE_FRAC * sigma0).
BETA_SCALE_FRAC = 0.5
# LKJ concentration on the between-unit correlation matrix.
LKJ_CONCENTRATION = 2.0

CORR_STRUCTURES = ("lkj", "diag")
POP_DISTS = ("normal", "student_t")

# Gamma prior on the Student-t degrees of freedom `nu` (shared across groups).
NU_PRIOR_SHAPE = 2.0
NU_PRIOR_RATE = 0.1


# --------------------------------------------------------------------- shared machinery


@lru_cache(maxsize=16)
def sum_to_zero_basis(n: int) -> np.ndarray:
    """(n, n-1) matrix with orthonormal columns spanning {x : sum(x) = 0}."""
    if n < 1:
        raise ValueError(f"sum-to-zero basis needs n >= 1, got {n}")
    if n == 1:
        return np.zeros((1, 0))
    C = np.eye(n) - np.ones((n, n)) / n
    U, s, _Vt = np.linalg.svd(C)
    B = U[:, : n - 1]
    assert np.allclose(s[: n - 1], 1.0), s
    assert np.allclose(B.sum(axis=0), 0.0, atol=1e-10)
    return np.ascontiguousarray(B)


def _corr_cholesky(name: str, D: int, corr: str, lkj_concentration: float):
    """Cholesky factor of a correlation matrix shared across groups (identity if diag)."""
    if corr == "lkj":
        return numpyro.sample(name, dist.LKJCholesky(D, concentration=lkj_concentration))
    return jnp.eye(D)


def _scaled_cov(sigma, L_corr):
    """Sigma[g] = diag(sigma[g]) @ Omega @ diag(sigma[g]) for every group at once."""
    L_g = sigma[:, :, None] * L_corr[None, :, :]        # (n_groups, D, D)
    return L_g @ jnp.swapaxes(L_g, -1, -2)


def _student_t_weights(n_units: int, plate: str, *, nu_site: str = "nu",
                       u_site: str = "u"):
    """Per-unit scalar mixing weights `u ~ InvGamma(nu/2, nu/2)`."""
    nu = numpyro.sample(nu_site, dist.Gamma(NU_PRIOR_SHAPE, NU_PRIOR_RATE))
    with numpyro.plate(plate, n_units):
        u = numpyro.sample(u_site, dist.InverseGamma(nu / 2.0, nu / 2.0))
    return nu, u


def _t_sd_factor(nu):
    """sqrt(nu/(nu-2)): t scale -> SD."""
    return jnp.sqrt(jnp.clip(nu / jnp.clip(nu - 2.0, 1e-6), 1.0, 1e6))


# --------------------------------------------------------------------------- two level


def two_level_model(
    m_obs,
    S_obs,
    group_idx,
    n_groups: int,
    prior_loc,
    prior_scale,
    *,
    kappa: float = KAPPA,
    sigma_median_frac: float = SIGMA_MEDIAN_FRAC,
    sigma_log_sd: float = SIGMA_LOG_SD,
    corr: str = "lkj",
    lkj_concentration: float = LKJ_CONCENTRATION,
    pop_dist: str = "normal",
):
    """Two-level hierarchical model over stage-1 summaries (humans).

    Args:
        m_obs: (N, D) stage-1 means, or None to sample from the prior predictive.
        S_obs: (N, D, D) stage-1 covariances (fixed).
        group_idx: (N,) group index per unit.
        prior_loc, prior_scale: (D,) NPE prior in unconstrained space.
        corr: "lkj" (shared correlation) or "diag".
        pop_dist: "normal" or "student_t". Under student_t, `sigma_between` is the t
            scale and `sigma_between_sd` the implied SD.

    Sampled sites: mu_group (n_groups, D), log_sigma_between (n_groups, D), L_corr (D, D)
        if lkj, plus nu () and u (N,) if student_t.
    Deterministic sites: sigma_between (n_groups, D), sigma_between_sd if student_t.
    """
    if corr not in CORR_STRUCTURES:
        raise ValueError(f"corr must be one of {CORR_STRUCTURES}, got {corr!r}")
    if pop_dist not in POP_DISTS:
        raise ValueError(f"pop_dist must be one of {POP_DISTS}, got {pop_dist!r}")
    prior_loc = jnp.asarray(prior_loc)
    prior_scale = jnp.asarray(prior_scale)
    D = prior_loc.shape[0]

    mu_group = numpyro.sample(
        "mu_group",
        dist.Normal(
            jnp.broadcast_to(prior_loc, (n_groups, D)),
            jnp.broadcast_to(kappa * prior_scale, (n_groups, D)),
        ).to_event(2),
    )
    log_sigma_between = numpyro.sample(
        "log_sigma_between",
        dist.Normal(
            jnp.broadcast_to(jnp.log(sigma_median_frac * prior_scale), (n_groups, D)),
            sigma_log_sd,
        ).to_event(2),
    )
    sigma_between = numpyro.deterministic("sigma_between", jnp.exp(log_sigma_between))

    L_corr = _corr_cholesky("L_corr", D, corr, lkj_concentration)
    Sigma_between = _scaled_cov(sigma_between, L_corr)

    S_obs = jnp.asarray(S_obs)
    n_units = S_obs.shape[0]

    if pop_dist == "student_t":
        nu, u = _student_t_weights(n_units, "unit")
        numpyro.deterministic("sigma_between_sd", sigma_between * _t_sd_factor(nu))
        scale_g = u[:, None, None] * Sigma_between[group_idx]
    else:
        scale_g = Sigma_between[group_idx]

    cov = S_obs + scale_g                                    # (N, D, D)
    numpyro.sample(
        "obs",
        dist.MultivariateNormal(mu_group[group_idx], covariance_matrix=cov),
        obs=m_obs,
    )


# ------------------------------------------------------------------------- three level


def three_level_model(
    m_obs,
    S_obs,
    animal_idx,
    animal_group_idx,
    stage_idx,
    covariates,
    n_groups: int,
    n_animals: int,
    n_stages: int,
    prior_loc,
    prior_scale,
    *,
    reference_group: int = 0,
    kappa: float = KAPPA,
    sigma_median_frac: float = SIGMA_MEDIAN_FRAC,
    sigma_log_sd: float = SIGMA_LOG_SD,
    beta_scale_frac: float = BETA_SCALE_FRAC,
    corr: str = "lkj",
    lkj_concentration: float = LKJ_CONCENTRATION,
    pop_dist: str = "student_t",
    animal_dist: str = "normal",
    animal_stage: bool = False,
):
    """Session -> animal -> group model with stage as a fixed effect (marmosets, mice).

        m_tilde_i   ~ MVN( mu_animal[a(i)] + beta_stage[s(i)] + beta_gxs[g(i),s(i)]
                             + beta_cov . x_i ,
                           S_tilde_i + u_i * Sigma_within[g(i)] )
        mu_animal[a] ~ MVN( mu_group[g(a)] , Sigma_between[g(a)] )
        Sigma_within[g]  = diag(sigma_within[g])  Omega_w diag(sigma_within[g])
        Sigma_between[g] = diag(sigma_between[g]) Omega_b diag(sigma_between[g])

    `beta_gxs[reference_group] == 0`; `beta_stage` and the non-reference `beta_gxs` are
    sum-to-zero over stages via `sum_to_zero_basis`. `mu_animal` and the fixed effects are
    non-centred.

    Args:
        m_obs: (N, D) or None (prior predictive).
        S_obs: (N, D, D) per-session stage-1 covariance.
        animal_idx: (N,) session -> animal.
        animal_group_idx: (A,) animal -> group.
        stage_idx: (N,) session -> stage.
        covariates: (N, K) session covariates or None; `beta_cov` is (K, D).
        reference_group: group whose interaction terms are zero.
        animal_dist: "normal" or "student_t" for animals around the group mean.
        animal_stage: add an animal x stage random effect
            `delta[a,s] ~ N(0, diag(sigma_animal_stage[g(a)])^2)`.

    Sampled sites: mu_group, log_sigma_between, log_sigma_within, L_corr_between,
        L_corr_within, eta_animal, beta_stage_raw, beta_gxs_raw, beta_cov_raw, nu, u
        (+ nu_animal, u_animal when animal_dist="student_t"; log_sigma_animal_stage,
        eta_animal_stage when animal_stage).
    Deterministic sites: sigma_between, sigma_within, sigma_within_sd, mu_animal,
        beta_stage, beta_gxs, beta_cov (+ sigma_animal_stage).
    """
    if corr not in CORR_STRUCTURES:
        raise ValueError(f"corr must be one of {CORR_STRUCTURES}, got {corr!r}")
    if pop_dist not in POP_DISTS:
        raise ValueError(f"pop_dist must be one of {POP_DISTS}, got {pop_dist!r}")
    if animal_dist not in POP_DISTS:
        raise ValueError(f"animal_dist must be one of {POP_DISTS}, got {animal_dist!r}")
    if not (0 <= reference_group < n_groups):
        raise ValueError(
            f"reference_group {reference_group} out of range for {n_groups} groups"
        )

    prior_loc = jnp.asarray(prior_loc)
    prior_scale = jnp.asarray(prior_scale)
    D = prior_loc.shape[0]
    beta_scale = beta_scale_frac * prior_scale

    animal_idx = jnp.asarray(animal_idx)
    animal_group_idx = jnp.asarray(animal_group_idx)
    stage_idx = jnp.asarray(stage_idx)
    S_obs = jnp.asarray(S_obs)
    n_sessions = S_obs.shape[0]
    session_group_idx = animal_group_idx[animal_idx]

    # ---- population level ----
    mu_group = numpyro.sample(
        "mu_group",
        dist.Normal(
            jnp.broadcast_to(prior_loc, (n_groups, D)),
            jnp.broadcast_to(kappa * prior_scale, (n_groups, D)),
        ).to_event(2),
    )
    log_sigma_between = numpyro.sample(
        "log_sigma_between",
        dist.Normal(
            jnp.broadcast_to(jnp.log(sigma_median_frac * prior_scale), (n_groups, D)),
            sigma_log_sd,
        ).to_event(2),
    )
    log_sigma_within = numpyro.sample(
        "log_sigma_within",
        dist.Normal(
            jnp.broadcast_to(jnp.log(sigma_median_frac * prior_scale), (n_groups, D)),
            sigma_log_sd,
        ).to_event(2),
    )
    sigma_between = numpyro.deterministic("sigma_between", jnp.exp(log_sigma_between))
    sigma_within = numpyro.deterministic("sigma_within", jnp.exp(log_sigma_within))

    L_b = _corr_cholesky("L_corr_between", D, corr, lkj_concentration)
    L_w = _corr_cholesky("L_corr_within", D, corr, lkj_concentration)

    # ---- fixed effects, sum-to-zero by construction ----
    B = jnp.asarray(sum_to_zero_basis(n_stages))             # (n_stages, n_stages-1)

    beta_stage_raw = numpyro.sample(
        "beta_stage_raw",
        dist.Normal(jnp.zeros((n_stages - 1, D)), 1.0).to_event(2),
    )
    beta_stage = numpyro.deterministic(
        "beta_stage", B @ (beta_stage_raw * beta_scale)      # (n_stages, D)
    )

    n_nonref = n_groups - 1
    if n_nonref > 0:
        beta_gxs_raw = numpyro.sample(
            "beta_gxs_raw",
            dist.Normal(jnp.zeros((n_nonref, n_stages - 1, D)), 1.0).to_event(3),
        )
        gxs_nonref = jnp.einsum("sk,gkd->gsd", B, beta_gxs_raw * beta_scale)
        nonref = jnp.asarray(
            [g for g in range(n_groups) if g != reference_group], dtype=jnp.int32
        )
        beta_gxs = numpyro.deterministic(
            "beta_gxs",
            jnp.zeros((n_groups, n_stages, D)).at[nonref].set(gxs_nonref),
        )
    else:
        beta_gxs = numpyro.deterministic(
            "beta_gxs", jnp.zeros((n_groups, n_stages, D))
        )

    if covariates is not None:
        X = jnp.asarray(covariates)
        if X.ndim != 2:
            raise ValueError(f"covariates must be (N, K), got {X.shape}")
        K = X.shape[1]
        beta_cov_raw = numpyro.sample(
            "beta_cov_raw", dist.Normal(jnp.zeros((K, D)), 1.0).to_event(2)
        )
        beta_cov = numpyro.deterministic("beta_cov", beta_cov_raw * beta_scale)
        cov_term = X @ beta_cov                              # (N, D)
    else:
        cov_term = jnp.zeros((n_sessions, D))

    # ---- animal level, non-centred ----
    eta_animal = numpyro.sample(
        "eta_animal", dist.Normal(jnp.zeros((n_animals, D)), 1.0).to_event(2)
    )
    animal_shift = jnp.einsum("ij,aj->ai", L_b, eta_animal)  # (A, D)
    if animal_dist == "student_t":
        nu_a = numpyro.sample("nu_animal", dist.Gamma(NU_PRIOR_SHAPE, NU_PRIOR_RATE))
        with numpyro.plate("animal", n_animals):
            u_a = numpyro.sample("u_animal", dist.InverseGamma(nu_a / 2.0, nu_a / 2.0))
        animal_shift = jnp.sqrt(u_a)[:, None] * animal_shift
        numpyro.deterministic("sigma_between_sd", sigma_between * _t_sd_factor(nu_a))
    mu_animal = numpyro.deterministic(
        "mu_animal",
        mu_group[animal_group_idx] + sigma_between[animal_group_idx] * animal_shift,
    )

    # ---- session level ----
    eta_session = (
        mu_animal[animal_idx] + beta_stage[stage_idx]
        + beta_gxs[session_group_idx, stage_idx] + cov_term
    )
    if animal_stage:
        log_sigma_as = numpyro.sample(
            "log_sigma_animal_stage",
            dist.Normal(
                jnp.broadcast_to(jnp.log(sigma_median_frac * prior_scale), (n_groups, D)),
                sigma_log_sd,
            ).to_event(2),
        )
        sigma_as = numpyro.deterministic("sigma_animal_stage", jnp.exp(log_sigma_as))
        eta_as = numpyro.sample(
            "eta_animal_stage",
            dist.Normal(jnp.zeros((n_animals * n_stages, D)), 1.0).to_event(2),
        )
        cell = animal_idx * n_stages + stage_idx
        eta_session = eta_session + sigma_as[session_group_idx] * eta_as[cell]

    Sigma_within = _scaled_cov(sigma_within, L_w)             # (n_groups, D, D)
    if pop_dist == "student_t":
        nu, u = _student_t_weights(n_sessions, "session")
        numpyro.deterministic("sigma_within_sd", sigma_within * _t_sd_factor(nu))
        scale_i = u[:, None, None] * Sigma_within[session_group_idx]
    else:
        scale_i = Sigma_within[session_group_idx]

    numpyro.sample(
        "obs",
        dist.MultivariateNormal(eta_session, covariance_matrix=S_obs + scale_i),
        obs=m_obs,
    )


def model_hyperparams(
    *,
    kappa: float = KAPPA,
    sigma_median_frac: float = SIGMA_MEDIAN_FRAC,
    sigma_log_sd: float = SIGMA_LOG_SD,
    corr: str = "lkj",
    lkj_concentration: float = LKJ_CONCENTRATION,
    pop_dist: str = "normal",
    animal_dist: str | None = None,
    beta_scale_frac: float | None = None,
    animal_stage: bool = False,
) -> dict:
    """The hyperparameter block, for the manifest and for prior-sensitivity sweeps."""
    out = dict(
        kappa=kappa,
        sigma_median_frac=sigma_median_frac,
        sigma_log_sd=sigma_log_sd,
        corr=corr,
        lkj_concentration=lkj_concentration,
        pop_dist=pop_dist,
        nu_prior_shape=NU_PRIOR_SHAPE if pop_dist == "student_t" else None,
        nu_prior_rate=NU_PRIOR_RATE if pop_dist == "student_t" else None,
    )
    if animal_dist is not None:
        out["animal_dist"] = animal_dist
    if beta_scale_frac is not None:
        out["beta_scale_frac"] = beta_scale_frac
    if animal_stage:
        out["animal_stage"] = True
    return out
