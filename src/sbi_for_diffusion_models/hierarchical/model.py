"""Stage-2 NumPyro models.

`two_level_model` — humans: one session per subject, so the stage-1 unit IS the subject.
`three_level_model` — marmosets/mice: sessions nest inside animals nest inside groups, with
stage as a fixed effect and engagement as a session-level covariate (Task 5 of
HIERARCHICAL_PLAN.md).

The key structural point, derived in the plan: because each unit's implied likelihood is
Gaussian in `z` and the level above it is Gaussian too, the per-session latent marginalises
out analytically. So there are NO per-session latent VECTORS here — the observation is the
stage-1 summary `m_tilde` with known covariance `S_tilde`, and

    two-level:    m_tilde_j ~ MVN( mu_group[g(j)]  , S_tilde_j + u_j * Sigma_between[g(j)] )
    three-level:  m_tilde_i ~ MVN( eta_i           , S_tilde_i + u_i * Sigma_within[g(i)]  )

with `eta_i = mu_animal[a(i)] + beta_stage[s(i)] + beta_gxs[g(i),s(i)] + beta_cov . x_i`.
That is an ordinary Gaussian measurement-error (random-effects meta-analysis) model. The
only per-unit latent is the SCALAR Student-t mixing weight `u`, which is what keeps the
marginalisation intact while still giving a robust population.

Naming: the between-unit scale sites are `sigma_between` (animal-to-animal) and
`sigma_within` (session-to-session within an animal). They were called `tau` until Task 5;
that collided with the model PARAMETER named `tau` (non-decision time), which made
`variability_contrasts.csv` read `param=tau, quantity=log_tau_ratio`. Renamed for both
models at once so the two stay consistent. The model is mathematically unchanged.

Hyperpriors are weakly informative and expressed relative to the NPE prior scale `sigma0`,
which is the only sensible reference: it is the scale on which these parameters were
defined. `KAPPA` and `SIGMA_LOG_SD` are the knobs a prior-sensitivity analysis should vary.
"""
from __future__ import annotations

from functools import lru_cache

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

# Group means: centred on the NPE prior mean, KAPPA times wider than the NPE prior. Wide
# enough not to constrain the group mean, centred so the scale is sane.
KAPPA = 3.0
# Between-unit SD: log-normal with median SIGMA_MEDIAN_FRAC * sigma0.
SIGMA_MEDIAN_FRAC = 0.5
SIGMA_LOG_SD = 0.5
# Fixed effects (stage, group x stage, covariates): N(0, BETA_SCALE_FRAC * sigma0).
BETA_SCALE_FRAC = 0.5
# LKJ concentration on the between-unit correlation matrix. 2.0 mildly favours less
# correlation than uniform, which regularises the low-n groups.
LKJ_CONCENTRATION = 2.0

CORR_STRUCTURES = ("lkj", "diag")
POP_DISTS = ("normal", "student_t")

# Prior on the population degrees of freedom when pop_dist="student_t". Mean 20, so the
# Normal limit is well inside the prior's support and the data decide how heavy the tails
# need to be. `nu` is SHARED across groups: with 10 PMS subjects (or 15 Shank3 animals) a
# group-specific nu is hopeless, whereas one nu pooled over every unit is comfortably
# estimable.
NU_PRIOR_SHAPE = 2.0
NU_PRIOR_RATE = 0.1


# --------------------------------------------------------------------- shared machinery


@lru_cache(maxsize=16)
def sum_to_zero_basis(n: int) -> np.ndarray:
    """(n, n-1) matrix with orthonormal columns spanning {x : sum(x) = 0}.

    Used to impose the identifiability constraints on `beta_stage` and `beta_gxs` by
    CONSTRUCTION rather than by a soft penalty or by post-hoc centring. `B @ raw` sums to
    zero exactly for any `raw`, so the sampler never explores the redundant direction and
    the group main effect (which lives in `mu_group`) cannot be confounded with it.

    Columns are the first n-1 left singular vectors of the centring matrix
    `I - 11'/n`, whose non-zero singular values are all exactly 1 — so the basis is
    orthonormal and `raw ~ N(0, s)` gives every contrast the same prior scale.
    """
    if n < 2:
        raise ValueError(f"sum-to-zero basis needs n >= 2, got {n}")
    C = np.eye(n) - np.ones((n, n)) / n
    U, s, _Vt = np.linalg.svd(C)
    B = U[:, : n - 1]
    assert np.allclose(s[: n - 1], 1.0), s
    assert np.allclose(B.sum(axis=0), 0.0, atol=1e-10)
    return np.ascontiguousarray(B)


def _corr_cholesky(name: str, D: int, corr: str, lkj_concentration: float):
    """Cholesky factor of a correlation matrix, SHARED across groups.

    Sharing is deliberate: 15 Shank3 animals cannot identify their own 7x7 correlation
    matrix, and letting them try produces a wildly uncertain Sigma that then contaminates
    the variability contrast. Group-specific SCALES with a shared correlation is the
    estimable version of "is this group more variable".
    """
    if corr == "lkj":
        return numpyro.sample(name, dist.LKJCholesky(D, concentration=lkj_concentration))
    return jnp.eye(D)


def _scaled_cov(sigma, L_corr):
    """Sigma[g] = diag(sigma[g]) @ Omega @ diag(sigma[g]) for every group at once."""
    L_g = sigma[:, :, None] * L_corr[None, :, :]        # (n_groups, D, D)
    return L_g @ jnp.swapaxes(L_g, -1, -2)


def _student_t_weights(n_units: int, plate: str, *, nu_site: str = "nu",
                       u_site: str = "u"):
    """Scalar mixing weights `u ~ InvGamma(nu/2, nu/2)`, giving an exact multivariate t.

    This particular parameterisation is chosen because it PRESERVES the analytic
    marginalisation: `MVN(mu, u * Sigma)` mixed over `u` is a multivariate t, and the
    observation stays `MVN(mu, S + u * Sigma)`. Cost is one scalar per unit rather than D,
    and the per-unit `u` doubles as an outlier diagnostic.
    """
    nu = numpyro.sample(nu_site, dist.Gamma(NU_PRIOR_SHAPE, NU_PRIOR_RATE))
    with numpyro.plate(plate, n_units):
        u = numpyro.sample(u_site, dist.InverseGamma(nu / 2.0, nu / 2.0))
    return nu, u


def _t_sd_factor(nu):
    """sqrt(nu/(nu-2)): the factor from a t's SCALE to its actual SD (finite for nu > 2)."""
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

    Parameters
    ----------
    m_obs : (N, D) or None
        Stage-1 `m_tilde` per unit. Pass None to sample from the prior predictive, which is
        how the SBC simulator generates data — that guarantees the simulator and the model
        cannot disagree.
    S_obs : (N, D, D)
        Stage-1 `S_tilde` per unit. KNOWN, not estimated: this is the measurement error.
    group_idx : (N,) int
        Group index per unit, into `0..n_groups-1`.
    prior_loc, prior_scale : (D,)
        The NPE prior in unconstrained space (mu0, sigma0). Read from the model spec.
    corr : "lkj" | "diag"
        Structure of the between-unit correlation. "lkj" shares ONE correlation matrix
        across groups (group-specific scales), which keeps it estimable when a group is
        small; "diag" forces independence across dimensions.
    pop_dist : "normal" | "student_t"
        Population distribution across units. "student_t" is the ROBUST option and exists
        because a small number of units get genuine boundary fits from NPE (drift or
        non-decision time pinned at zero for a subject who plausibly disengaged). Under a
        Normal population one such unit in a 10-subject group inflates that group's
        `sigma_between` several-fold, manufacturing a "greater variability" result out of
        one bad fit.

        Note `Sigma_between` is then the t's SCALE, whose implied variance is
        `nu/(nu-2)` times larger; `sigma_between_sd` reports the actual SD. Because `nu` is
        shared, BETWEEN-GROUP contrasts of log sigma are identical either way — the factor
        cancels.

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
):
    """Session -> animal -> group model with stage as a fixed effect (marmosets, mice).

        m_tilde_i   ~ MVN( mu_animal[a(i)] + beta_stage[s(i)] + beta_gxs[g(i),s(i)]
                             + beta_cov . x_i ,
                           S_tilde_i + u_i * Sigma_within[g(i)] )
        mu_animal[a] ~ MVN( mu_group[g(a)] , Sigma_between[g(a)] )
        Sigma_within[g]  = diag(sigma_within[g])  Omega_w diag(sigma_within[g])
        Sigma_between[g] = diag(sigma_between[g]) Omega_b diag(sigma_between[g])

    Design choices that are NOT optional (see HIERARCHICAL_PLAN.md, "Stage 2"):

    * **`sigma_within` AND `sigma_between` are indexed by group.** That is what makes the
      "is the affected group more variable" claim estimable, at both levels. The
      session-level one has no analogue in the frequentist analysis.
    * **`Omega_w` and `Omega_b` are each shared across groups.** 15 Shank3 animals cannot
      identify their own 7x7 correlation matrix.
    * **Identifiability.** The group MAIN effect lives in `mu_group`. The interaction is
      treatment-coded — `beta_gxs[reference_group, s] == 0` for every `s` — and
      sum-to-zero over stages within each non-reference group. `beta_stage` is sum-to-zero
      over stages. Both constraints are imposed by construction through an orthonormal
      sum-to-zero basis, so the redundant directions do not exist in the sampled space at
      all. Without both, the group main effect and the interaction are confounded.
    * **Non-centred parameterisation for `mu_animal`** (and for the fixed effects), because
      when `sigma_between` is small the centred form is a funnel and NUTS diverges. This is
      the first thing to check if divergences appear — raising `target_accept` treats the
      symptom.
    * **No per-session latent vector.** `z_i` marginalises out analytically; the only
      per-session latent is the scalar Student-t weight `u_i`.

    Parameters
    ----------
    m_obs : (N, D) or None
        `None` samples from the prior predictive (used by SBC, so the simulator and the
        model are literally the same code).
    S_obs : (N, D, D)
        Known per-session measurement covariance from stage 1.
    animal_idx : (N,) int      session -> animal
    animal_group_idx : (A,) int  animal -> group
    stage_idx : (N,) int       session -> stage
    covariates : (N, K) float or None
        Session-level covariates, e.g. engagement as a 0/1 indicator. `beta_cov` has shape
        (K, D). Engagement is a COVARIATE rather than a filter on purpose: no session is
        deleted over an accuracy bar that is miscalibrated at 60-40.
    reference_group : int
        Index of the group whose interaction terms are pinned to zero.
    animal_dist : "normal" | "student_t"
        Distribution of animals around their group mean. Normal by default; the t variant
        is exposed because Task 3 showed a Normal POPULATION fabricates variability
        findings at the level where the outliers live.

    Sampled sites: mu_group, log_sigma_between, log_sigma_within, L_corr_between,
        L_corr_within, eta_animal, beta_stage_raw, beta_gxs_raw, beta_cov_raw, nu, u
        (+ nu_animal, u_animal when animal_dist="student_t").
    Deterministic sites: sigma_between, sigma_within, sigma_within_sd, mu_animal,
        beta_stage, beta_gxs, beta_cov.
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
    return out
