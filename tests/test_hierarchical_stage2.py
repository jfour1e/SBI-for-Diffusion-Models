"""Tests for the stage-2 model, contrasts, and loaders (Task 3 of HIERARCHICAL_PLAN.md).

Deliberately MCMC-free: these check the model's density and the contrast algebra directly,
which is where a silent error would do real damage. Sampler behaviour is covered by SBC
(`scripts/hierarchical_validate.py`), not here.
"""
from __future__ import annotations

import numpy as np
import pytest

from sbi_for_diffusion_models.hierarchical import (
    HUMAN_SPEC,
    alignment,
    group_mean_contrasts,
    group_means_natural,
    shrinkage_estimates,
    two_level_model,
    unconstrained_prior,
    variability_contrasts,
)

PRIOR = unconstrained_prior("lapse_noleak_ar_human")
D = PRIOR.n_dims
LABELS = ["TD", "ASD", "PMS"]


# ----------------------------------------------------------------------------- model


def test_model_marginal_covariance_is_S_plus_Sigma_between():
    """The whole point of the marginalisation: the observation covariance must be
    S_tilde_j + Sigma_between[g], not one or the other."""
    import jax.numpy as jnp
    from numpyro.infer.util import log_density

    rng = np.random.default_rng(0)
    N = 5
    A = rng.standard_normal((N, D, D)) * 0.1
    S_obs = np.einsum("nij,nkj->nik", A, A) + np.eye(D) * 0.05
    group_idx = np.array([0, 1, 2, 1, 0], dtype=np.int32)
    m_obs = rng.standard_normal((N, D)) * 0.1

    mu_group = rng.standard_normal((3, D)) * 0.2
    tau = np.exp(rng.standard_normal((3, D)) * 0.1) * 0.3
    L_corr = np.eye(D)

    params = {
        "mu_group": jnp.asarray(mu_group),
        "log_sigma_between": jnp.asarray(np.log(tau)),
        "L_corr": jnp.asarray(L_corr),
    }
    lp, _ = log_density(
        two_level_model, (m_obs, S_obs, group_idx, 3, PRIOR.loc_arr, PRIOR.scale_arr),
        {}, params,
    )

    # Manual: the same priors plus an explicit MVN per unit with cov S_j + diag(tau_g^2).
    from scipy.stats import multivariate_normal, norm

    manual = norm.logpdf(
        mu_group, PRIOR.loc_arr, 3.0 * PRIOR.scale_arr
    ).sum()
    manual += norm.logpdf(
        np.log(tau), np.log(0.5 * PRIOR.scale_arr), 0.5
    ).sum()
    # LKJCholesky log-density at the identity. No Jacobian term for
    # log_sigma_between -> sigma_between: it is a deterministic, not a sample site.
    import numpyro.distributions as dist

    manual += float(dist.LKJCholesky(D, concentration=2.0).log_prob(jnp.asarray(L_corr)))
    for n in range(N):
        g = group_idx[n]
        cov = S_obs[n] + np.diag(tau[g] ** 2)
        manual += multivariate_normal.logpdf(m_obs[n], mu_group[g], cov)

    assert float(lp) == pytest.approx(manual, rel=1e-5, abs=1e-4)


def test_model_rejects_unknown_corr():
    with pytest.raises(ValueError, match="corr must be one of"):
        two_level_model(None, np.zeros((2, D, D)), np.zeros(2, dtype=np.int32), 1,
                        PRIOR.loc_arr, PRIOR.scale_arr, corr="wishart")


def test_prior_predictive_shapes_and_diag_option():
    import jax
    from numpyro.infer import Predictive

    N = 6
    S_obs = np.broadcast_to(np.eye(D) * 0.02, (N, D, D)).copy()
    group_idx = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)

    for corr, expect_lkj in (("lkj", True), ("diag", False)):
        pred = Predictive(two_level_model, num_samples=7)
        out = pred(jax.random.PRNGKey(1), None, S_obs, group_idx, 3,
                   PRIOR.loc_arr, PRIOR.scale_arr, corr=corr)
        assert out["obs"].shape == (7, N, D)
        assert out["mu_group"].shape == (7, 3, D)
        assert out["sigma_between"].shape == (7, 3, D)
        assert ("L_corr" in out) is expect_lkj


# ------------------------------------------------------------------------- contrasts


def _draws(offsets, n_draws=2000, seed=0):
    """Posterior-like draws where group g has mean shifted by offsets[g] in every dim."""
    rng = np.random.default_rng(seed)
    mu = np.empty((n_draws, len(offsets), D))
    for g, off in enumerate(offsets):
        mu[:, g, :] = off + 0.01 * rng.standard_normal((n_draws, D))
    return mu


def test_group_mean_contrast_sign_convention():
    """Positive must mean the non-reference group is HIGHER, matching the existing
    frequentist scripts' Shank3-WT convention."""
    mu = _draws([0.0, 0.5, -0.5])          # TD=0, ASD=+0.5, PMS=-0.5
    df = group_mean_contrasts(mu, LABELS, "TD", PRIOR)
    asd = df[df.group == "ASD"]
    pms = df[df.group == "PMS"]
    assert np.all(asd["median"] > 0.4)
    assert np.all(pms["median"] < -0.4)
    assert np.all(asd["p_positive"] > 0.99)
    assert np.all(pms["p_positive"] < 0.01)
    # The reference group must not contrast against itself.
    assert set(df.group) == {"ASD", "PMS"}
    assert len(df) == 2 * D


def test_group_mean_contrast_standardised_by_reference_tau():
    mu = _draws([0.0, 0.5, 0.0])
    tau = np.full((mu.shape[0], 3, D), 0.25)
    df = group_mean_contrasts(mu, LABELS, "TD", PRIOR, sigma_between=tau)
    asd = df[df.group == "ASD"]
    # delta ~ 0.5, tau_ref = 0.25 -> standardised ~ 2.0
    assert np.allclose(asd["std_median"], 2.0, atol=0.05)


def test_contrast_rejects_bad_reference():
    with pytest.raises(ValueError, match="reference"):
        group_mean_contrasts(_draws([0.0, 0.1]), ["TD", "ASD"], "PMS", PRIOR)


def test_variability_contrast_is_a_log_ratio():
    n = 1500
    tau = np.empty((n, 3, D))
    tau[:, 0, :] = 0.2      # TD
    tau[:, 1, :] = 0.4      # ASD, exactly 2x
    tau[:, 2, :] = 0.1      # PMS, exactly 0.5x
    df = variability_contrasts(tau, LABELS, "TD", PRIOR)
    asd = df[df.group == "ASD"]
    pms = df[df.group == "PMS"]
    assert np.allclose(asd["median"], np.log(2.0), atol=1e-9)
    assert np.allclose(asd["fold_change"], 2.0, atol=1e-6)
    assert np.allclose(pms["fold_change"], 0.5, atol=1e-6)


def test_group_means_natural_respects_support_and_monotone_median():
    mu = _draws([0.0, 1.0, -1.0])
    df = group_means_natural(mu, LABELS, PRIOR)
    for name, kind in zip(PRIOR.param_names, PRIOR.kinds):
        sub = df[df.param == name]
        if kind == "sigmoid":
            assert np.all((sub["median"] > 0) & (sub["median"] < 1)), name
        elif kind == "exp":
            assert np.all(sub["median"] > 0), name
        # Monotone transform => credible interval stays ordered.
        assert np.all(sub["lo95"] <= sub["median"]) and np.all(sub["median"] <= sub["hi95"])


# ------------------------------------------------------------------------- shrinkage


def test_shrinkage_pulls_uninformative_units_toward_the_group_mean():
    """A unit with a huge S_tilde carries no information and must be pulled to the group
    mean; a unit with a tiny S_tilde must stay put. This is the whole value of the
    hierarchy for the low-trial PMS subjects."""
    n_draws = 200
    group_mean = 1.0
    mu = np.full((n_draws, 1, D), group_mean)
    tau = np.full((n_draws, 1, D), 0.3)

    m_obs = np.array([[5.0] * D, [5.0] * D])          # both far from the group mean
    S_obs = np.stack([np.eye(D) * 100.0, np.eye(D) * 1e-4])  # vague, then sharp
    group_idx = np.zeros(2, dtype=np.int32)

    df = shrinkage_estimates(m_obs, S_obs, group_idx, mu, tau, None, PRIOR,
                             unit_names=["vague", "sharp"], n_draws=n_draws)
    vague = df[df.unit == "vague"].iloc[0]
    sharp = df[df.unit == "sharp"].iloc[0]
    for name in PRIOR.param_names:
        assert abs(vague[f"{name}_shrunk"] - group_mean) < 0.05, name
        assert abs(sharp[f"{name}_shrunk"] - 5.0) < 0.05, name
        # Shrinkage cannot increase the uncertainty of the vague unit.
        assert vague[f"{name}_shrunk_sd"] < vague[f"{name}_raw_sd"], name


def test_shrinkage_reports_shift_in_raw_sd_units():
    n_draws = 100
    mu = np.zeros((n_draws, 1, D))
    tau = np.full((n_draws, 1, D), 0.5)
    m_obs = np.ones((1, D)) * 2.0
    S_obs = np.eye(D)[None, ...].copy()
    df = shrinkage_estimates(m_obs, S_obs, np.zeros(1, dtype=np.int32), mu, tau, None,
                             PRIOR, n_draws=n_draws)
    row = df.iloc[0]
    for name in PRIOR.param_names:
        # Shrunk toward 0 from 2.0, so the shift is negative.
        assert row[f"{name}_shift_sd"] < 0


# ------------------------------------------------------------------------- alignment


def test_alignment_detects_same_and_opposite_directions():
    """`alignment` pairs draws by independent resampling, which is correct because the two
    species' fits are independent — so alignment is only high when BOTH posteriors are
    concentrated on a direction, not merely when they happen to share draw indices."""
    rng = np.random.default_rng(2)
    # Every component well away from zero, so per-dimension sign agreement is meaningful.
    # (With a random direction, a component smaller than the noise flips sign legitimately —
    # which is correct behaviour, just not what this test is checking.)
    direction = np.array([0.4, -0.4, 0.4, -0.4, 0.4, -0.4, 0.4][:D])
    direction /= np.linalg.norm(direction)

    # Concentrated posteriors: signal well above the draw-to-draw noise.
    a = direction + 0.05 * rng.standard_normal((800, D))
    b = direction + 0.05 * rng.standard_normal((800, D))
    same = alignment(a, b, PRIOR, seed=1)
    assert same["cosine_median"] > 0.95
    assert all(v > 0.9 for v in same["sign_agreement"].values())

    c = -direction + 0.05 * rng.standard_normal((800, D))
    opp = alignment(a, c, PRIOR, seed=1)
    assert opp["cosine_median"] < -0.95
    assert all(v < 0.1 for v in opp["sign_agreement"].values())


def test_alignment_is_low_for_diffuse_posteriors_even_if_inputs_match():
    """Two diffuse zero-centred clouds carry no directional information, so alignment must
    NOT report agreement just because the same array was passed twice."""
    rng = np.random.default_rng(9)
    a = rng.standard_normal((800, D))
    res = alignment(a, a.copy(), PRIOR, seed=1)
    assert abs(res["cosine_median"]) < 0.25


def test_alignment_of_unrelated_contrasts_is_centred_near_zero():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((1500, D))
    b = rng.standard_normal((1500, D))
    res = alignment(a, b, PRIOR, seed=2)
    assert abs(res["cosine_median"]) < 0.25
    assert res["n_paired_draws"] == 1500


# ------------------------------------------------------------------------------- io


def test_units_to_arrays_orders_groups_by_spec_and_drops_absent_ones():
    from sbi_for_diffusion_models.hierarchical import units_to_arrays
    from sbi_for_diffusion_models.hierarchical.stage1 import unit_stats
    from sbi_for_diffusion_models.hierarchical.transforms import to_constrained

    rng = np.random.default_rng(4)
    units = []
    # Only TD and PMS present; ASD absent. Spec order is (TD, ASD, PMS).
    for i, g in enumerate(["PMS", "TD", "PMS"]):
        z = PRIOR.loc_arr + 0.1 * PRIOR.scale_arr * rng.standard_normal((800, D))
        theta = to_constrained(z, PRIOR.kinds)
        units.append(unit_stats(theta, PRIOR, unit=f"s{i}", meta=dict(group=g)))

    m, S, gi, labels = units_to_arrays(units, HUMAN_SPEC)
    assert labels == ["TD", "PMS"]           # spec order preserved, ASD dropped
    assert list(gi) == [1, 0, 1]
    assert m.shape == (3, D) and S.shape == (3, D, D)


def test_units_to_arrays_errors_when_no_group_metadata():
    from sbi_for_diffusion_models.hierarchical import units_to_arrays
    from sbi_for_diffusion_models.hierarchical.stage1 import unit_stats
    from sbi_for_diffusion_models.hierarchical.transforms import to_constrained

    rng = np.random.default_rng(5)
    z = PRIOR.loc_arr + 0.1 * PRIOR.scale_arr * rng.standard_normal((800, D))
    u = unit_stats(to_constrained(z, PRIOR.kinds), PRIOR, unit="x")
    with pytest.raises(ValueError, match="no unit carries a group"):
        units_to_arrays([u], HUMAN_SPEC)


def test_load_human_units_missing_table_is_an_error():
    from sbi_for_diffusion_models.hierarchical import load_human_units

    with pytest.raises(FileNotFoundError, match="missing subject table"):
        load_human_units("definitely/not/a/dir", HUMAN_SPEC)


# --------------------------------------------------- io: marmoset per-session (Task 4)

# The whitespace key is real: four marmoset session_datetime values look like this, so the
# writer/reader pair has to agree on how they become directory names.
_SESSIONS = [
    dict(animal="Aayla", group="WT", stage="100-0",
         session_datetime="01-Mar-2024-11-31-45", n_trials=196, accuracy=0.93,
         engaged=True),
    dict(animal="Aayla", group="WT", stage="60-40",
         session_datetime="20-Dec-2023-   09-32-59", n_trials=7, accuracy=0.55,
         engaged=False),
    dict(animal="Callisto", group="Shank3", stage="randomProb",
         session_datetime="23-May-2025-10-23-07", n_trials=83, accuracy=0.61,
         engaged=True),
]


def _write_session_outdir(tmp_path, sessions=None, *, write_posteriors=True, seed=0):
    """Build a minimal `group_outputs_sessions/` tree, as the fit script writes it."""
    import pandas as pd

    from sbi_for_diffusion_models.hierarchical import session_dirname
    from sbi_for_diffusion_models.hierarchical.transforms import (
        to_constrained,
        unconstrained_prior,
    )

    sessions = _SESSIONS if sessions is None else sessions
    prior = unconstrained_prior("lapse_noleak_ar")
    rng = np.random.default_rng(seed)
    rows = []
    for i, s in enumerate(sessions):
        if write_posteriors:
            # Informative enough that full prior division stays admissible.
            z = (prior.loc_arr
                 + 0.3 * prior.scale_arr * rng.standard_normal((600, prior.n_dims)))
            d = tmp_path / "animals" / s["animal"] / s["stage"] / session_dirname(
                s["session_datetime"]
            )
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "posterior.npy", to_constrained(z, prior.kinds))
        rows.append(dict(s))
    pd.DataFrame(rows).to_csv(tmp_path / "all_sessions.csv", index=False)
    return str(tmp_path)


def test_load_marmoset_session_units_carries_the_stage2_metadata(tmp_path):
    """Task 5 consumes these units, not the CSV, so the meta must carry everything the
    three-level model indexes on: animal, group, stage, engagement, and trial count."""
    from sbi_for_diffusion_models.hierarchical import (
        MARMOSET_SPEC,
        load_marmoset_session_units,
    )

    units = load_marmoset_session_units(_write_session_outdir(tmp_path), MARMOSET_SPEC)
    assert len(units) == 3
    for u, s in zip(units, _SESSIONS):
        assert u.meta["animal"] == s["animal"]
        assert u.meta["group"] == s["group"]
        assert u.meta["stage"] == s["stage"]
        assert u.meta["session_datetime"] == s["session_datetime"]
        assert u.meta["n_trials"] == s["n_trials"]
        assert u.meta["engaged"] is s["engaged"]
        # The unit id must distinguish sessions of the same animal AND the same stage.
        assert u.unit == f"{s['animal']}/{s['stage']}/{s['session_datetime']}"
        assert u.m_tilde.shape == (MARMOSET_SPEC.prior().n_dims,)
    assert len({u.unit for u in units}) == 3


def test_load_marmoset_session_units_survives_whitespace_session_keys(tmp_path):
    """Four real session keys contain runs of internal whitespace; the round trip through
    the directory name must not lose or mangle them."""
    from sbi_for_diffusion_models.hierarchical import (
        MARMOSET_SPEC,
        load_marmoset_session_units,
        session_dirname,
    )

    assert session_dirname("20-Dec-2023-   09-32-59") == "20-Dec-2023-_09-32-59"
    units = load_marmoset_session_units(_write_session_outdir(tmp_path), MARMOSET_SPEC)
    keys = {u.meta["session_datetime"] for u in units}
    assert "20-Dec-2023-   09-32-59" in keys


def test_load_marmoset_session_units_keeps_short_sessions_by_default(tmp_path):
    """No trial floor is the deliberate default: a 7-trial session is kept and simply gets
    a wider S_tilde. `min_trials` exists only for the sensitivity arms."""
    from sbi_for_diffusion_models.hierarchical import (
        MARMOSET_SPEC,
        load_marmoset_session_units,
    )

    outdir = _write_session_outdir(tmp_path)
    assert len(load_marmoset_session_units(outdir, MARMOSET_SPEC)) == 3
    kept = load_marmoset_session_units(outdir, MARMOSET_SPEC, min_trials=50)
    assert [u.meta["n_trials"] for u in kept] == [196, 83]


def test_load_marmoset_session_units_missing_posterior_is_an_error(tmp_path):
    """A silent skip would quietly change the design, so it must raise."""
    from sbi_for_diffusion_models.hierarchical import (
        MARMOSET_SPEC,
        load_marmoset_session_units,
        session_dirname,
    )

    outdir = _write_session_outdir(tmp_path)
    s = _SESSIONS[1]
    (tmp_path / "animals" / s["animal"] / s["stage"]
     / session_dirname(s["session_datetime"]) / "posterior.npy").unlink()
    with pytest.raises(FileNotFoundError, match="1 sessions .* have no posterior.npy"):
        load_marmoset_session_units(outdir, MARMOSET_SPEC)


def test_load_marmoset_session_units_rejects_unknown_group_and_stage(tmp_path):
    from sbi_for_diffusion_models.hierarchical import (
        MARMOSET_SPEC,
        load_marmoset_session_units,
    )

    bad_group = [dict(_SESSIONS[0], group="SHANK3")]     # the engagement CSV's spelling
    with pytest.raises(ValueError, match="not in the marmoset spec"):
        load_marmoset_session_units(
            _write_session_outdir(tmp_path / "g", sessions=bad_group), MARMOSET_SPEC
        )

    bad_stage = [dict(_SESSIONS[0], stage="50-50")]
    with pytest.raises(ValueError, match="stages"):
        load_marmoset_session_units(
            _write_session_outdir(tmp_path / "s", sessions=bad_stage), MARMOSET_SPEC
        )


def test_load_marmoset_session_units_missing_table_is_an_error():
    from sbi_for_diffusion_models.hierarchical import (
        MARMOSET_SPEC,
        load_marmoset_session_units,
    )

    with pytest.raises(FileNotFoundError, match="missing session table"):
        load_marmoset_session_units("definitely/not/a/dir", MARMOSET_SPEC)


def test_load_marmoset_session_units_feeds_units_to_arrays(tmp_path):
    """End to end: the loader's output must drop straight into the stage-2 arrays with the
    spec's group order (WT first, as the reference group)."""
    from sbi_for_diffusion_models.hierarchical import (
        MARMOSET_SPEC,
        load_marmoset_session_units,
        units_to_arrays,
    )

    units = load_marmoset_session_units(_write_session_outdir(tmp_path), MARMOSET_SPEC)
    m, S, gi, labels = units_to_arrays(units, MARMOSET_SPEC)
    Dm = MARMOSET_SPEC.prior().n_dims
    assert labels == ["WT", "Shank3"]
    assert list(gi) == [0, 0, 1]
    assert m.shape == (3, Dm) and S.shape == (3, Dm, Dm)


# ------------------------------------------------- three-level model (Task 5, marmosets)

MPRIOR = unconstrained_prior("lapse_noleak_ar")
DM = MPRIOR.n_dims


def _three_level_design(seed=0, n_animals=6, n_stages=4, n_sess=3):
    """A small but structurally complete design: 2 groups, animals nested in groups,
    every animal seen at every stage, one 0/1 covariate."""
    from sbi_for_diffusion_models.hierarchical import three_level_model  # noqa: F401

    rng = np.random.default_rng(seed)
    animal_group_idx = np.array([0, 0, 0, 1, 1, 1][:n_animals], dtype=np.int32)
    animal_idx, stage_idx = [], []
    for a in range(n_animals):
        for s in range(n_stages):
            for _ in range(n_sess):
                animal_idx.append(a)
                stage_idx.append(s)
    animal_idx = np.array(animal_idx, dtype=np.int32)
    stage_idx = np.array(stage_idx, dtype=np.int32)
    N = len(animal_idx)
    A = rng.standard_normal((N, DM, DM)) * 0.08
    S_obs = np.einsum("nij,nkj->nik", A, A) + np.eye(DM) * 0.04
    X = rng.integers(0, 2, size=(N, 1)).astype(float)
    return dict(S_obs=S_obs, animal_idx=animal_idx,
                animal_group_idx=animal_group_idx, stage_idx=stage_idx, X=X,
                n_groups=2, n_animals=n_animals, n_stages=n_stages, N=N)


def test_sum_to_zero_basis_is_orthonormal_and_centred():
    from sbi_for_diffusion_models.hierarchical import sum_to_zero_basis

    for n in (2, 3, 6, 7):
        B = sum_to_zero_basis(n)
        assert B.shape == (n, n - 1)
        assert np.allclose(B.T @ B, np.eye(n - 1), atol=1e-12)
        assert np.allclose(B.sum(axis=0), 0.0, atol=1e-12)
        # Anything the basis can express sums to zero, for arbitrary coefficients.
        raw = np.random.default_rng(0).standard_normal((n - 1, 3))
        assert np.allclose((B @ raw).sum(axis=0), 0.0, atol=1e-12)


def test_three_level_identifiability_constraints_hold_in_the_prior_predictive():
    """`beta_gxs[reference] == 0` for every stage, and `sum_s beta_gxs[g,s] == 0` for the
    non-reference groups, and `sum_s beta_stage[s] == 0`. If either fails, the group main
    effect and the interaction are confounded and every per-stage contrast is wrong."""
    import jax
    from numpyro.infer import Predictive

    from sbi_for_diffusion_models.hierarchical import three_level_model

    d = _three_level_design()
    for ref in (0, 1):
        pred = Predictive(three_level_model, num_samples=25)
        out = pred(jax.random.PRNGKey(3), None, d["S_obs"], d["animal_idx"],
                   d["animal_group_idx"], d["stage_idx"], d["X"], d["n_groups"],
                   d["n_animals"], d["n_stages"], MPRIOR.loc_arr, MPRIOR.scale_arr,
                   reference_group=ref)
        bg = np.asarray(out["beta_gxs"])          # (n, G, S, D)
        bs = np.asarray(out["beta_stage"])        # (n, S, D)
        assert bg.shape == (25, 2, d["n_stages"], DM)
        assert np.allclose(bg[:, ref], 0.0), f"reference group {ref} interaction is not zero"
        assert np.abs(bg.sum(axis=2)).max() < 1e-5, "beta_gxs does not sum to zero over stages"
        assert np.abs(bs.sum(axis=1)).max() < 1e-5, "beta_stage does not sum to zero"
        # The non-reference group's interaction must not be degenerate as well as zero.
        nonref = 1 - ref
        assert np.abs(bg[:, nonref]).max() > 1e-3


def test_three_level_marginal_covariance_is_S_plus_u_Sigma_within():
    """The whole point of the marginalisation: the session observation covariance must be
    `S_tilde_i + u_i * Sigma_within[g(i)]`, with the mean carrying the animal, stage,
    interaction and covariate terms. Mirrors the two-level density test."""
    import jax.numpy as jnp
    import numpyro.distributions as dist
    from numpyro.infer.util import log_density
    from scipy.stats import invgamma, multivariate_normal, norm

    from sbi_for_diffusion_models.hierarchical import (
        sum_to_zero_basis,
        three_level_model,
    )

    d = _three_level_design(seed=1, n_animals=4, n_stages=3, n_sess=2)
    G, S, A, N = d["n_groups"], d["n_stages"], d["n_animals"], d["N"]
    ref = 0
    rng = np.random.default_rng(7)
    m_obs = rng.standard_normal((N, DM)) * 0.1

    kappa, s_frac, s_log_sd, beta_frac, lkj = 3.0, 0.5, 0.5, 0.5, 2.0
    mu_group = rng.standard_normal((G, DM)) * 0.2
    log_sb = np.log(np.exp(rng.standard_normal((G, DM)) * 0.1) * 0.3)
    log_sw = np.log(np.exp(rng.standard_normal((G, DM)) * 0.1) * 0.2)
    beta_stage_raw = rng.standard_normal((S - 1, DM)) * 0.3
    beta_gxs_raw = rng.standard_normal((G - 1, S - 1, DM)) * 0.3
    beta_cov_raw = rng.standard_normal((1, DM)) * 0.3
    eta_animal = rng.standard_normal((A, DM)) * 0.5
    nu = 7.0
    u = np.exp(rng.standard_normal(N) * 0.2)

    params = {
        "mu_group": jnp.asarray(mu_group),
        "log_sigma_between": jnp.asarray(log_sb),
        "log_sigma_within": jnp.asarray(log_sw),
        "L_corr_between": jnp.eye(DM),
        "L_corr_within": jnp.eye(DM),
        "beta_stage_raw": jnp.asarray(beta_stage_raw),
        "beta_gxs_raw": jnp.asarray(beta_gxs_raw),
        "beta_cov_raw": jnp.asarray(beta_cov_raw),
        "eta_animal": jnp.asarray(eta_animal),
        "nu": jnp.asarray(nu),
        "u": jnp.asarray(u),
    }
    lp, _ = log_density(
        three_level_model,
        (m_obs, d["S_obs"], d["animal_idx"], d["animal_group_idx"], d["stage_idx"],
         d["X"], G, A, S, MPRIOR.loc_arr, MPRIOR.scale_arr),
        dict(reference_group=ref, pop_dist="student_t", animal_dist="normal"),
        params,
    )

    # ---- rebuild the same density by hand ----
    sb, sw = np.exp(log_sb), np.exp(log_sw)
    bscale = beta_frac * MPRIOR.scale_arr
    B = sum_to_zero_basis(S)
    beta_stage = B @ (beta_stage_raw * bscale)                        # (S, D)
    gxs = np.zeros((G, S, DM))
    gxs[1] = np.einsum("sk,kd->sd", B, beta_gxs_raw[0] * bscale)
    beta_cov = beta_cov_raw * bscale
    mu_animal = mu_group[d["animal_group_idx"]] + sb[d["animal_group_idx"]] * eta_animal

    manual = norm.logpdf(mu_group, MPRIOR.loc_arr, kappa * MPRIOR.scale_arr).sum()
    manual += norm.logpdf(log_sb, np.log(s_frac * MPRIOR.scale_arr), s_log_sd).sum()
    manual += norm.logpdf(log_sw, np.log(s_frac * MPRIOR.scale_arr), s_log_sd).sum()
    manual += 2 * float(dist.LKJCholesky(DM, concentration=lkj).log_prob(jnp.eye(DM)))
    manual += norm.logpdf(beta_stage_raw, 0.0, 1.0).sum()
    manual += norm.logpdf(beta_gxs_raw, 0.0, 1.0).sum()
    manual += norm.logpdf(beta_cov_raw, 0.0, 1.0).sum()
    manual += norm.logpdf(eta_animal, 0.0, 1.0).sum()
    manual += float(dist.Gamma(2.0, 0.1).log_prob(nu))
    manual += invgamma.logpdf(u, nu / 2.0, scale=nu / 2.0).sum()
    for n in range(N):
        a = d["animal_idx"][n]
        g = d["animal_group_idx"][a]
        s = d["stage_idx"][n]
        mean = mu_animal[a] + beta_stage[s] + gxs[g, s] + d["X"][n] @ beta_cov
        cov = d["S_obs"][n] + u[n] * np.diag(sw[g] ** 2)
        manual += multivariate_normal.logpdf(m_obs[n], mean, cov)

    assert float(lp) == pytest.approx(manual, rel=1e-5, abs=1e-3)


def test_three_level_rejects_bad_arguments():
    from sbi_for_diffusion_models.hierarchical import three_level_model

    d = _three_level_design()
    common = (None, d["S_obs"], d["animal_idx"], d["animal_group_idx"], d["stage_idx"],
              d["X"], d["n_groups"], d["n_animals"], d["n_stages"],
              MPRIOR.loc_arr, MPRIOR.scale_arr)
    with pytest.raises(ValueError, match="corr must be one of"):
        three_level_model(*common, corr="wishart")
    with pytest.raises(ValueError, match="animal_dist must be one of"):
        three_level_model(*common, animal_dist="cauchy")
    with pytest.raises(ValueError, match="reference_group"):
        three_level_model(*common, reference_group=5)


def test_three_level_prior_predictive_shapes():
    import jax
    from numpyro.infer import Predictive

    from sbi_for_diffusion_models.hierarchical import three_level_model

    d = _three_level_design(seed=2)
    pred = Predictive(three_level_model, num_samples=5)
    out = pred(jax.random.PRNGKey(0), None, d["S_obs"], d["animal_idx"],
               d["animal_group_idx"], d["stage_idx"], d["X"], d["n_groups"],
               d["n_animals"], d["n_stages"], MPRIOR.loc_arr, MPRIOR.scale_arr,
               pop_dist="student_t")
    assert out["obs"].shape == (5, d["N"], DM)
    assert out["mu_group"].shape == (5, 2, DM)
    assert out["mu_animal"].shape == (5, d["n_animals"], DM)
    assert out["sigma_between"].shape == (5, 2, DM)
    assert out["sigma_within"].shape == (5, 2, DM)
    assert out["beta_cov"].shape == (5, 1, DM)
    assert out["u"].shape == (5, d["N"])
    # No per-session latent VECTOR: that is the analytic marginalisation.
    assert not any(k.startswith("z_") for k in out)


# --------------------------------------------------------- three-level contrasts + design


def test_per_stage_contrast_equals_delta_plus_interaction_and_averages_to_delta():
    from sbi_for_diffusion_models.hierarchical import per_stage_contrasts

    n, G, S = 500, 2, 3
    mu = np.zeros((n, G, DM))
    mu[:, 1, :] = 0.4                                   # Delta = +0.4 everywhere
    bg = np.zeros((n, G, S, DM))
    bg[:, 1, 0, :] = 0.3
    bg[:, 1, 1, :] = -0.1
    bg[:, 1, 2, :] = -0.2                               # sums to zero over stages
    df = per_stage_contrasts(mu, bg, ["WT", "Shank3"], ["s0", "s1", "s2"], "WT", MPRIOR)
    got = {s: df[(df.stage == s)]["median"].to_numpy() for s in ("s0", "s1", "s2")}
    assert np.allclose(got["s0"], 0.7)
    assert np.allclose(got["s1"], 0.3)
    assert np.allclose(got["s2"], 0.2)
    # Stage-averaged per-stage contrast reproduces the main effect exactly.
    assert np.allclose(np.mean([got[s] for s in got], axis=0), 0.4)


def test_per_stage_contrast_refuses_nonzero_reference_interaction():
    from sbi_for_diffusion_models.hierarchical import per_stage_contrasts

    mu = np.zeros((10, 2, DM))
    bg = np.zeros((10, 2, 2, DM))
    bg[:, 0, 0, :] = 0.1                                # reference group must be zero
    with pytest.raises(ValueError, match="not zero for the reference group"):
        per_stage_contrasts(mu, bg, ["WT", "Shank3"], ["a", "b"], "WT", MPRIOR)


def test_variability_contrast_labels_its_level():
    from sbi_for_diffusion_models.hierarchical import variability_contrasts

    sig = np.empty((100, 2, DM))
    sig[:, 0, :] = 0.2
    sig[:, 1, :] = 0.4
    for level in ("between", "within"):
        df = variability_contrasts(sig, ["WT", "Shank3"], "WT", MPRIOR, level=level)
        assert set(df.level) == {level}
        assert set(df.quantity) == {f"log_sigma_{level}_ratio"}
        assert np.allclose(df["fold_change"], 2.0)


def test_covariate_effects_shape_and_naming():
    from sbi_for_diffusion_models.hierarchical import covariate_effects

    beta = np.zeros((200, 1, DM))
    beta[:, 0, :] = 0.25
    df = covariate_effects(beta, ["engaged"], MPRIOR)
    assert len(df) == DM
    assert set(df.covariate) == {"engaged"}
    assert np.allclose(df["median"], 0.25)


def test_units_to_design_builds_and_self_checks_the_indices(tmp_path):
    """The indexing is the single most dangerous thing here to get wrong, so the design
    object re-derives it and asserts agreement. This checks the mapping is right AND that
    the self-check would notice if it were not."""
    from sbi_for_diffusion_models.hierarchical import (
        MARMOSET_SPEC,
        load_marmoset_session_units,
        units_to_design,
    )

    sessions = [
        dict(animal="Aayla", group="WT", stage="100-0",
             session_datetime="01-Mar-2024-11-31-45", n_trials=196, accuracy=0.9,
             engaged=True),
        dict(animal="Aayla", group="WT", stage="70-30",
             session_datetime="02-Mar-2024-11-31-45", n_trials=150, accuracy=0.8,
             engaged=False),
        dict(animal="Callisto", group="Shank3", stage="70-30",
             session_datetime="23-May-2025-10-23-07", n_trials=83, accuracy=0.61,
             engaged=True),
    ]
    outdir = _write_session_outdir(tmp_path, sessions=sessions)
    units = load_marmoset_session_units(outdir, MARMOSET_SPEC)
    d = units_to_design(units, MARMOSET_SPEC)

    assert d.group_labels == ["WT", "Shank3"]           # spec order, reference first
    assert d.animal_labels == ["Aayla", "Callisto"]
    assert d.stage_labels == ["100-0", "70-30"]         # spec order, absent stages dropped
    assert list(d.animal_idx) == [0, 0, 1]
    assert list(d.animal_group_idx) == [0, 1]
    assert list(d.stage_idx) == [0, 1, 1]
    assert list(d.session_group_idx) == [0, 0, 1]
    assert d.covariate_names == ["engaged"]
    assert d.X.tolist() == [[1.0], [0.0], [1.0]]
    assert d.reference_index("WT") == 0

    # The self-check must actually catch a corrupted index vector.
    bad = d.__class__(**{**d.__dict__, "stage_idx": d.stage_idx[::-1].copy()})
    with pytest.raises(AssertionError, match="stage_idx mismatch"):
        bad.check(units)


def test_units_to_design_rejects_an_animal_in_two_groups(tmp_path):
    from sbi_for_diffusion_models.hierarchical import (
        MARMOSET_SPEC,
        load_marmoset_session_units,
        units_to_design,
    )

    sessions = [
        dict(animal="Aayla", group="WT", stage="100-0",
             session_datetime="01-Mar-2024-11-31-45", n_trials=196, accuracy=0.9,
             engaged=True),
        dict(animal="Aayla", group="Shank3", stage="70-30",
             session_datetime="02-Mar-2024-11-31-45", n_trials=150, accuracy=0.8,
             engaged=True),
    ]
    units = load_marmoset_session_units(
        _write_session_outdir(tmp_path, sessions=sessions), MARMOSET_SPEC)
    with pytest.raises(ValueError, match="more than one group"):
        units_to_design(units, MARMOSET_SPEC)


def test_units_to_design_refuses_a_two_level_species():
    from sbi_for_diffusion_models.hierarchical import HUMAN_SPEC, units_to_design

    with pytest.raises(ValueError, match="no subject level"):
        units_to_design([], HUMAN_SPEC)


def test_prior_subset_drops_a_dimension_exactly():
    """The 6-dimensional sensitivity arm. The NPE prior is diagonal, so its marginal over a
    subset is the same family with entries removed — nothing is approximated."""
    sub = MPRIOR.subset(tuple(p for p in MPRIOR.param_names if p != "p_lapse"))
    assert sub.n_dims == MPRIOR.n_dims - 1
    assert "p_lapse" not in sub.param_names
    keep = [i for i, p in enumerate(MPRIOR.param_names) if p != "p_lapse"]
    assert np.allclose(sub.loc_arr, MPRIOR.loc_arr[keep])
    assert np.allclose(sub.scale_arr, MPRIOR.scale_arr[keep])
    assert list(sub.subset_indices(sub.param_names)) == list(range(sub.n_dims))
    with pytest.raises(ValueError, match="unknown parameters"):
        MPRIOR.subset(("nope",))


def test_load_marmoset_session_units_can_drop_a_parameter(tmp_path):
    from sbi_for_diffusion_models.hierarchical import (
        MARMOSET_SPEC,
        load_marmoset_session_units,
    )

    outdir = _write_session_outdir(tmp_path)
    full = load_marmoset_session_units(outdir, MARMOSET_SPEC)
    six = load_marmoset_session_units(outdir, MARMOSET_SPEC, drop_params=("p_lapse",))
    assert full[0].m_tilde.shape == (DM,)
    assert six[0].m_tilde.shape == (DM - 1,)
    assert six[0].S_tilde.shape == (DM - 1, DM - 1)
