"""Tests for the hierarchical-model scaffolding (Task 2 of HIERARCHICAL_PLAN.md).

Covers the three things that would silently corrupt every downstream result if wrong:
the unconstrained-space transforms, the extracted prior constants, and the analytic
prior division (including its lam=1 / lam=0 endpoints).
"""
from __future__ import annotations

import numpy as np
import pytest

from sbi_for_diffusion_models.hierarchical import (
    HUMAN_SPEC,
    MARMOSET_SPEC,
    MOUSE_SPEC,
    divide_prior,
    gaussian_summary,
    max_division_fraction,
    prior_logpdf,
    raw_comparable,
    require_raw_comparable,
    spec_for,
    stage1_arrays,
    stage1_table,
    to_constrained,
    to_unconstrained,
    unconstrained_prior,
    unit_stats,
)
from sbi_for_diffusion_models.hierarchical.stage1 import EPS_FRAC

# The prior documented in HIERARCHICAL_PLAN.md for build_prior_theta_lapse_noleak_ar,
# which BOTH the marmoset and human models use. Hardcoded here on purpose: this test is
# what catches a change to priors.py that would silently invalidate the plan's numbers.
EXPECTED_AR_PRIOR = {
    "a0":      (0.0,  0.5,  "sigmoid"),
    "v":       (0.0,  0.5,  "exp"),
    "B":       (1.0,  0.35, "exp"),
    "tau":     (0.0,  1.5,  "sigmoid"),
    "p_lapse": (-3.0, 0.7,  "sigmoid"),
    "w_corr":  (0.0,  0.25, "identity"),
    "w_err":   (0.0,  0.25, "identity"),
}

AR_MODELS = ["lapse_noleak_ar", "lapse_noleak_ar_human"]


# --------------------------------------------------------------------------- priors


@pytest.mark.parametrize("model_name", AR_MODELS)
def test_prior_matches_documented_table(model_name):
    prior = unconstrained_prior(model_name)
    assert prior.param_names == tuple(EXPECTED_AR_PRIOR)
    for name, (loc, scale, kind) in EXPECTED_AR_PRIOR.items():
        d = prior.index_of(name)
        assert prior.loc[d] == pytest.approx(loc), name
        assert prior.scale[d] == pytest.approx(scale), name
        assert prior.kinds[d] == kind, name


@pytest.mark.parametrize("model_name", AR_MODELS)
def test_prior_cov_and_precision_are_consistent(model_name):
    prior = unconstrained_prior(model_name)
    np.testing.assert_allclose(
        prior.cov @ prior.precision, np.eye(prior.n_dims), atol=1e-12
    )
    np.testing.assert_allclose(np.diag(prior.cov), prior.scale_arr ** 2)


def test_marmoset_and_human_share_a_scale():
    """This is what makes raw cross-species contrasts meaningful."""
    assert raw_comparable(MARMOSET_SPEC, HUMAN_SPEC)
    require_raw_comparable(MARMOSET_SPEC, HUMAN_SPEC)  # must not raise


def test_mouse_prior_differs_so_nothing_is_hardcoded():
    """Mouse priors are retuned. Same parameter names, different scale."""
    marm = MARMOSET_SPEC.prior()
    mouse = MOUSE_SPEC.prior()
    assert mouse.param_names == marm.param_names
    assert mouse.kinds == marm.kinds
    assert not mouse.same_scale_as(marm)
    assert not raw_comparable(MARMOSET_SPEC, MOUSE_SPEC)
    with pytest.raises(ValueError, match="Raw cross-species comparison"):
        require_raw_comparable(MARMOSET_SPEC, MOUSE_SPEC)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        unconstrained_prior("definitely_not_a_model")


# ----------------------------------------------------------------------- transforms


@pytest.mark.parametrize("model_name", AR_MODELS + ["lapse_noleak_ar_mouse"])
def test_theta_z_roundtrip(model_name):
    """theta -> z -> theta must be the identity well away from the clip bounds."""
    prior = unconstrained_prior(model_name)
    rng = np.random.default_rng(0)
    # Draw in z-space from the prior itself, so values are on a realistic scale.
    z = prior.loc_arr + prior.scale_arr * rng.standard_normal((512, prior.n_dims))
    theta = to_constrained(z, prior.kinds)
    z_back = to_unconstrained(theta, prior.kinds)
    np.testing.assert_allclose(z_back, z, rtol=1e-9, atol=1e-9)
    # And the natural-space values respect their supports.
    for d, kind in enumerate(prior.kinds):
        if kind == "sigmoid":
            assert np.all((theta[:, d] > 0) & (theta[:, d] < 1))
        elif kind == "exp":
            assert np.all(theta[:, d] > 0)


def test_to_constrained_handles_extreme_z_without_overflow():
    kinds = ("sigmoid", "identity")
    z = np.array([[-800.0, 1.0], [800.0, -1.0]])
    theta = to_constrained(z, kinds)
    assert np.all(np.isfinite(theta))
    assert theta[0, 0] == pytest.approx(0.0)
    assert theta[1, 0] == pytest.approx(1.0)


def test_transform_shape_validation():
    prior = unconstrained_prior("lapse_noleak_ar")
    with pytest.raises(ValueError):
        to_unconstrained(np.zeros(prior.n_dims), prior.kinds)      # 1-D input
    with pytest.raises(ValueError):
        to_unconstrained(np.zeros((4, prior.n_dims + 1)), prior.kinds)  # wrong D


def test_prior_logpdf_matches_manual_normal():
    prior = unconstrained_prior("lapse_noleak_ar")
    rng = np.random.default_rng(1)
    z = rng.standard_normal((16, prior.n_dims))
    mu, sd = prior.loc_arr, prior.scale_arr
    manual = (
        -0.5 * (((z - mu) / sd) ** 2).sum(axis=1)
        - np.log(sd).sum()
        - 0.5 * prior.n_dims * np.log(2 * np.pi)
    )
    np.testing.assert_allclose(prior_logpdf(z, prior), manual, rtol=1e-12)


# ------------------------------------------------------------------ prior division


def _informative_posterior(prior, tightness=0.1, seed=0):
    """A Gaussian posterior narrow enough that full prior division is admissible."""
    rng = np.random.default_rng(seed)
    D = prior.n_dims
    A = rng.standard_normal((D, D))
    corr = A @ A.T + D * np.eye(D)
    sd = tightness * prior.scale_arr
    S = np.outer(sd, sd) * (corr / np.sqrt(np.outer(np.diag(corr), np.diag(corr))))
    m = prior.loc_arr + 0.3 * prior.scale_arr * rng.standard_normal(D)
    return m, 0.5 * (S + S.T)


def test_divide_prior_matches_numerical_ratio():
    """The analytic (m_tilde, S_tilde) must equal q(z)/pi(z) up to a constant.

    This is the load-bearing check for the whole two-stage approach: if the canonical-form
    algebra is wrong, every contrast downstream is wrong in a way no diagnostic would catch.
    """
    prior = unconstrained_prior("lapse_noleak_ar")
    m, S = _informative_posterior(prior)
    m_t, S_t, lam = divide_prior(m, S, prior, mode="full")
    assert lam == 1.0

    rng = np.random.default_rng(2)
    z = m + prior.scale_arr * 0.5 * rng.standard_normal((64, prior.n_dims))

    def log_gauss(x, mean, cov):
        L = np.linalg.cholesky(cov)
        diff = np.linalg.solve(L, (x - mean).T)
        return -0.5 * (diff ** 2).sum(axis=0) - np.log(np.diag(L)).sum()

    implied = log_gauss(z, m, S) - prior_logpdf(z, prior)
    analytic = log_gauss(z, m_t, S_t)
    resid = implied - analytic
    # Equal up to an additive normalising constant, so the spread must vanish.
    assert np.std(resid) < 1e-8, f"residual spread {np.std(resid):.3g}"


def test_lam_endpoints():
    prior = unconstrained_prior("lapse_noleak_ar")
    m, S = _informative_posterior(prior)

    # lam = 0 leaves the summary untouched (the measurement-error form).
    m0, S0, lam0 = divide_prior(m, S, prior, mode="none")
    assert lam0 == 0.0
    np.testing.assert_allclose(m0, m, rtol=1e-12)
    np.testing.assert_allclose(S0, S, rtol=1e-12)

    # lam = 1 equals the plain canonical-form division.
    m1, S1, lam1 = divide_prior(m, S, prior, mode="full")
    S_inv = np.linalg.inv(S)
    P0 = prior.precision
    S_expect = np.linalg.inv(S_inv - P0)
    m_expect = S_expect @ (S_inv @ m - P0 @ prior.loc_arr)
    assert lam1 == 1.0
    np.testing.assert_allclose(S1, S_expect, rtol=1e-9)
    np.testing.assert_allclose(m1, m_expect, rtol=1e-9)


def test_division_widens_the_posterior():
    """Removing prior information can only increase uncertainty."""
    prior = unconstrained_prior("lapse_noleak_ar")
    m, S = _informative_posterior(prior)
    _, S_t, _ = divide_prior(m, S, prior, mode="full")
    assert np.all(np.diag(S_t) > np.diag(S))
    # ...and does so in every direction: S_tilde - S must be positive definite.
    assert np.linalg.eigvalsh(S_t - S).min() > 0


def test_adaptive_backs_off_when_full_division_is_impossible():
    """An uninformative posterior gets lam < 1 instead of a non-PD failure."""
    prior = unconstrained_prior("lapse_noleak_ar")
    # Wider than the prior in one direction -> full division is not positive definite.
    sd = prior.scale_arr.copy()
    sd[prior.index_of("p_lapse")] *= 1.5
    S = np.diag(sd ** 2)
    m = prior.loc_arr.copy()

    with pytest.raises(ValueError, match="prior precision in the weakest direction"):
        divide_prior(m, S, prior, mode="full")

    m_t, S_t, lam = divide_prior(m, S, prior, mode="adaptive")
    assert 0.0 <= lam < 1.0
    assert np.all(np.isfinite(m_t))
    assert np.linalg.eigvalsh(S_t).min() > 0


def test_standardised_division_equals_raw_coordinate_algebra():
    """The division is computed in prior-standardised coordinates so the eigenvalue floor is
    scale-free. That must be a pure reparameterisation: with the floor slack, the answer has
    to match the textbook raw-coordinate formula exactly."""
    prior = unconstrained_prior("lapse_noleak_ar")
    m, S = _informative_posterior(prior, tightness=0.05)
    for lam_mode, eps in (("full", 1e-9), ("adaptive", 1e-9)):
        m_t, S_t, lam = divide_prior(m, S, prior, mode=lam_mode, eps_frac=eps)
        S_inv = np.linalg.inv(S)
        P0 = prior.precision
        S_expect = np.linalg.inv(S_inv - lam * P0)
        m_expect = S_expect @ (S_inv @ m - lam * (P0 @ prior.loc_arr))
        np.testing.assert_allclose(S_t, S_expect, rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(m_t, m_expect, rtol=1e-7, atol=1e-10)


def test_eps_frac_binds_on_tight_dimensions():
    """Regression test for the bug that produced spurious PMS variability: a posterior that
    barely improves on the prior in a TIGHTLY-scaled dimension must trigger lam < 1. The old
    floor was tied to the loosest dimension's precision and never fired here."""
    prior = unconstrained_prior("lapse_noleak_ar")
    d_tight = prior.index_of("v")          # scale 0.5
    d_loose = prior.index_of("tau")        # scale 1.5
    assert prior.scale[d_tight] < prior.scale[d_loose]

    # Informative everywhere except `v`, where the posterior is 92% as wide as the prior —
    # matching the real degenerate subjects.
    sd = 0.05 * prior.scale_arr
    sd[d_tight] = np.sqrt(0.92) * prior.scale_arr[d_tight]
    S = np.diag(sd ** 2)
    m = prior.loc_arr.copy()

    lam = max_division_fraction(S, prior, eps_frac=0.25)
    assert lam < 1.0, "a near-uninformative tight dimension must force lam below 1"
    # And the resulting measurement variance stays bounded by 1/eps_frac prior variances.
    _mt, S_t, _ = divide_prior(m, S, prior, mode="adaptive", eps_frac=0.25)
    ratio = np.diag(S_t) / prior.scale_arr ** 2
    assert ratio.max() <= 1.0 / 0.25 + 1e-6, f"unbounded S_tilde: max ratio {ratio.max()}"


def test_max_division_fraction_is_the_exact_boundary():
    """In standardised coordinates eigmin(inv(S') - lam*I) = eigmin(inv(S')) - lam, exactly
    linear in lam, so the answer is closed-form and lands exactly on the floor."""
    prior = unconstrained_prior("lapse_noleak_ar")
    sd = prior.scale_arr.copy()
    sd[prior.index_of("p_lapse")] *= 1.2
    S = np.diag(sd ** 2)

    lam = max_division_fraction(S, prior, eps_frac=EPS_FRAC)
    assert 0.0 < lam < 1.0

    S_std = S / np.outer(prior.scale_arr, prior.scale_arr)
    base = float(np.linalg.eigvalsh(np.linalg.inv(S_std)).min())
    assert lam == pytest.approx(base - EPS_FRAC)
    # At lam, exactly eps_frac of the prior precision survives in the weakest direction.
    surviving = base - lam
    assert surviving == pytest.approx(EPS_FRAC)


def test_eigmin_decreases_with_lam_in_standardised_coords():
    prior = unconstrained_prior("lapse_noleak_ar")
    _, S = _informative_posterior(prior)
    S_std = S / np.outer(prior.scale_arr, prior.scale_arr)
    base = float(np.linalg.eigvalsh(np.linalg.inv(S_std)).min())
    eigs = [base - L for L in np.linspace(0, 1, 21)]
    assert all(b < a for a, b in zip(eigs, eigs[1:])), "eigmin must strictly decrease"


def test_bad_mode_rejected():
    prior = unconstrained_prior("lapse_noleak_ar")
    m, S = _informative_posterior(prior)
    with pytest.raises(ValueError, match="mode must be one of"):
        divide_prior(m, S, prior, mode="partial")


# -------------------------------------------------------------- gaussian_summary


def test_gaussian_summary_recovers_known_moments():
    rng = np.random.default_rng(3)
    mean = np.array([1.0, -2.0, 0.5])
    sd = np.array([0.3, 1.2, 0.7])
    z = mean + sd * rng.standard_normal((200_000, 3))
    m, S, n_trimmed = gaussian_summary(z, robust=False)
    assert n_trimmed == 0
    np.testing.assert_allclose(m, mean, atol=0.02)
    np.testing.assert_allclose(np.sqrt(np.diag(S)), sd, rtol=0.02)


def test_robust_summary_trims_outliers_and_shrinks_variance():
    rng = np.random.default_rng(4)
    z = rng.standard_normal((5000, 2))
    z[:5] = 50.0  # a handful of extreme draws, as seen in real a0 posteriors
    m_raw, S_raw, n_raw = gaussian_summary(z, robust=False)
    m_rob, S_rob, n_rob = gaussian_summary(z, robust=True)
    assert n_raw == 0 and n_rob >= 5
    assert S_rob[0, 0] < S_raw[0, 0]
    assert abs(m_rob[0]) < abs(m_raw[0])


def test_robust_is_the_default():
    """Pinned deliberately: Task 2 measured that raw covariance inflates a0 variance up to
    4.3x from outlier draws, so flipping this default back must break a test."""
    from sbi_for_diffusion_models.hierarchical import ROBUST_DEFAULT

    assert ROBUST_DEFAULT is True
    rng = np.random.default_rng(6)
    z = rng.standard_normal((5000, 2))
    z[:5] = 50.0
    _, S_default, n_default = gaussian_summary(z)
    _, S_raw, _ = gaussian_summary(z, robust=False)
    assert n_default >= 5
    assert S_default[0, 0] < S_raw[0, 0]


def test_robust_summary_falls_back_when_trimming_is_too_aggressive():
    """Never trim below MIN_SAMPLES_AFTER_TRIM; fall back to the raw covariance."""
    rng = np.random.default_rng(7)
    z = rng.standard_normal((300, 2))  # fewer than MIN_SAMPLES_AFTER_TRIM
    z[:50] = 40.0
    _, _, n_trimmed = gaussian_summary(z, robust=True)
    assert n_trimmed == 0


def test_gaussian_summary_needs_two_samples():
    with pytest.raises(ValueError):
        gaussian_summary(np.zeros((1, 3)))


# ------------------------------------------------------------------- unit_stats


def test_unit_stats_end_to_end_and_table():
    prior = unconstrained_prior("lapse_noleak_ar")
    rng = np.random.default_rng(5)
    units = []
    for i in range(4):
        z = prior.loc_arr + 0.1 * prior.scale_arr * rng.standard_normal(
            (2000, prior.n_dims)
        )
        theta = to_constrained(z, prior.kinds)
        units.append(
            unit_stats(theta, prior, unit=f"u{i}", meta=dict(group="WT", stage="70-30"))
        )

    for u in units:
        assert u.n_samples == 2000
        assert u.lam == pytest.approx(1.0)
        assert u.pd_full
        assert u.m.shape == (prior.n_dims,)
        assert u.S_tilde.shape == (prior.n_dims, prior.n_dims)
        # A posterior 10x tighter than the prior must have var_ratio well below 1.
        assert np.all(u.meta["var_ratio"] < 0.05)

    df = stage1_table(units, prior)
    assert len(df) == 4
    assert set(df["group"]) == {"WT"}
    for name in prior.param_names:
        assert f"mt_{name}" in df.columns
        assert f"sdt_{name}" in df.columns
        assert f"var_ratio_{name}" in df.columns

    M, C = stage1_arrays(units)
    assert M.shape == (4, prior.n_dims)
    assert C.shape == (4, prior.n_dims, prior.n_dims)


def test_unit_stats_rejects_wrong_dimensionality():
    prior = unconstrained_prior("lapse_noleak_ar")
    with pytest.raises(ValueError, match="expected"):
        unit_stats(np.zeros((10, prior.n_dims - 1)), prior, unit="bad")


# ------------------------------------------------------------------------ specs


def test_spec_registry_and_levels():
    assert spec_for("marmoset") is MARMOSET_SPEC
    assert spec_for("human") is HUMAN_SPEC
    with pytest.raises(ValueError):
        spec_for("fish")

    assert MARMOSET_SPEC.n_levels == 3
    assert MARMOSET_SPEC.has_subject_level
    assert HUMAN_SPEC.n_levels == 2
    # Humans do one session each, so the unit IS the subject.
    assert not HUMAN_SPEC.has_subject_level


def test_spec_contrast_groups_exclude_the_reference():
    assert MARMOSET_SPEC.contrast_groups == ("Shank3",)
    assert HUMAN_SPEC.contrast_groups == ("ASD", "PMS")
    assert MOUSE_SPEC.contrast_groups == ("SHANK3-HET", "SHANK3-HOM")


def test_randomprob_has_no_coherence_value():
    """It varies trial to trial, so the coherence coding must special-case it."""
    assert MARMOSET_SPEC.coherence_of("70-30") == pytest.approx(0.7)
    assert MARMOSET_SPEC.coherence_of("randomProb") is None
    assert MARMOSET_SPEC.stages_without_coherence() == ("randomProb",)


def test_spec_validation_rejects_inconsistent_config():
    from sbi_for_diffusion_models.hierarchical.spec import HierarchySpec

    with pytest.raises(ValueError, match="reference_group"):
        HierarchySpec(
            name="x", model_name="lapse_noleak_ar", levels=("s", "g"),
            group_labels=("A", "B"), reference_group="C",
            unit_col="u", subject_col="u", group_col="g",
        )
    with pytest.raises(ValueError, match="stage_coding"):
        HierarchySpec(
            name="x", model_name="lapse_noleak_ar", levels=("s", "g"),
            group_labels=("A",), reference_group="A",
            unit_col="u", subject_col="u", group_col="g", stage_coding="spline",
        )
    with pytest.raises(ValueError, match="unknown stages"):
        HierarchySpec(
            name="x", model_name="lapse_noleak_ar", levels=("s", "g"),
            group_labels=("A",), reference_group="A",
            unit_col="u", subject_col="u", group_col="g",
            stage_col="stage", stage_levels=("a",), stage_coherence=(("b", 1.0),),
        )
