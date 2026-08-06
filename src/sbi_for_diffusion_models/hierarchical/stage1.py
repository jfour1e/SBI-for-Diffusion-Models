"""Stage 1: turn per-unit NPE posterior samples into hierarchical-model observations.

For each unit (a marmoset session, or a human subject) we summarise its NPE posterior in
unconstrained space as a Gaussian `N(m, S)`, then divide out the NPE training prior to
recover the implied likelihood. In canonical form, with a division fraction `lam`:

    Lambda(lam) = inv(S) - lam * inv(Sigma0)
    h(lam)      = inv(S) @ m - lam * inv(Sigma0) @ mu0
    S_tilde     = inv(Lambda)          m_tilde = S_tilde @ h

`lam = 1` is full prior division (the correct generative semantics); `lam = 0` leaves
`(m_tilde, S_tilde) = (m, S)`, the naive measurement-error form. Fractional values in
between exist because `Lambda(1)` is NOT positive definite for about 29% of marmoset units
— Task 1 traced that almost entirely to `p_lapse`, which the marmoset data barely
constrain. See HIERARCHICAL_PLAN.md for the measurements.

Downstream, stage 2 needs only `(m_tilde, S_tilde)`: because the level above is Gaussian,
the per-unit latent marginalises out analytically and there are no per-session latents.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .transforms import UnconstrainedPrior, to_unconstrained

# Minimum fraction of the prior precision that must survive division IN EVERY DIRECTION,
# enforced in prior-standardised coordinates so it means the same thing in every dimension.
# Equivalently: no direction's measurement variance may exceed 1/EPS_FRAC times the prior
# variance.
#
# This started at 0.01 tied to the smallest prior precision, which was effectively inert for
# the tighter dimensions (`v`, `w_*`) and let near-uninformative posteriors produce point
# estimates tens of prior SDs from the prior mean — four human subjects, two of them in the
# 10-subject PMS group, which was enough on its own to manufacture a spurious 5-10x
# "increased between-subject variability" result. See HIERARCHICAL_PLAN.md.
EPS_FRAC = 0.25

# Robust covariance: drop samples further than this many robust SDs from the median on any
# dimension.
TRIM_SD = 6.0

# Robust estimation is the DEFAULT, on measured grounds (Task 2 of HIERARCHICAL_PLAN.md).
# Marmoset `a0` posteriors are a sharp spike plus a handful of far-flung draws — verified by
# eye to be outliers, not a second mode. Those draws inflate the `a0` variance by >1.25x in
# 96/287 units and up to 4.26x, which would make a third of units look materially less
# informative than they are and under-weight them in the hierarchy. Trimming removes that
# inflation without moving the mean (median shift 0.014 robust SDs) and leaves every other
# dimension essentially untouched (median inflation <=1.02). Pass robust=False for the raw
# sample covariance as a sensitivity check.
ROBUST_DEFAULT = True
# Never trim down below this many samples; fall back to the raw covariance instead.
MIN_SAMPLES_AFTER_TRIM = 500

DIVIDE_MODES = ("adaptive", "full", "none")


@dataclass(frozen=True)
class UnitStats:
    """Stage-1 summary for one unit, and the stage-2 observation derived from it."""

    unit: str
    n_samples: int
    m: np.ndarray = field(repr=False)          # (D,) posterior mean, unconstrained
    S: np.ndarray = field(repr=False)          # (D,D) posterior covariance, unconstrained
    lam: float                                 # prior-division fraction actually used
    m_tilde: np.ndarray = field(repr=False)    # (D,) stage-2 observation
    S_tilde: np.ndarray = field(repr=False)    # (D,D) its covariance
    min_eig_full: float                        # eigmin(Lambda) at lam=1
    pd_full: bool                              # whether full division was admissible
    n_trimmed: int = 0
    # Carries `var_ratio` (per-dimension posterior/prior variance ratio; >=1 means the data
    # did not improve on the prior there) plus any caller-supplied identifiers.
    meta: dict = field(default_factory=dict, repr=False)


def _symmetrise(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def gaussian_summary(
    z: np.ndarray, *, robust: bool = ROBUST_DEFAULT, trim_sd: float = TRIM_SD
) -> tuple[np.ndarray, np.ndarray, int]:
    """Gaussian summary (mean, covariance) of unconstrained posterior samples.

    With `robust=True` (the default — see `ROBUST_DEFAULT`), samples beyond `trim_sd` robust
    SDs (MAD-scaled) from the median on ANY dimension are dropped first. Returns
    (m, S, n_trimmed).
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"expected (n_samples, D), got {z.shape}")
    if len(z) < 2:
        raise ValueError(f"need >=2 samples to form a covariance, got {len(z)}")

    n_trimmed = 0
    if robust:
        med = np.median(z, axis=0)
        mad = np.median(np.abs(z - med), axis=0) * 1.4826
        mad = np.where(mad > 0, mad, np.inf)  # a degenerate dim never triggers a trim
        keep = (np.abs(z - med) / mad < trim_sd).all(axis=1)
        if keep.sum() >= MIN_SAMPLES_AFTER_TRIM:
            n_trimmed = int(len(z) - keep.sum())
            z = z[keep]

    m = z.mean(axis=0)
    S = _symmetrise(np.atleast_2d(np.cov(z, rowvar=False)))
    return m, S, n_trimmed


def _standardise(m: np.ndarray, S: np.ndarray, prior: UnconstrainedPrior):
    """Map to coordinates where the NPE prior is exactly N(0, I).

    Everything about the prior division is done here. The algebra is identical to working in
    raw coordinates (verified by test), but the eigenvalue floor becomes SCALE-FREE, which
    matters a great deal: in raw coordinates a single scalar floor is inevitably tied to one
    dimension's scale and is then far too weak for the tighter ones. That is exactly how
    near-uninformative `v` posteriors were slipping through and producing point estimates
    tens of prior SDs from the prior mean.
    """
    sd = prior.scale_arr
    m_std = (np.asarray(m) - prior.loc_arr) / sd
    S_std = _symmetrise(np.asarray(S) / np.outer(sd, sd))
    return m_std, S_std


def _destandardise(m_std: np.ndarray, S_std: np.ndarray, prior: UnconstrainedPrior):
    sd = prior.scale_arr
    return prior.loc_arr + sd * m_std, _symmetrise(S_std * np.outer(sd, sd))


def _eigmin_std(S_std_inv: np.ndarray, lam: float) -> float:
    """eigmin of the standardised precision inv(S') - lam*I."""
    return float(np.linalg.eigvalsh(_symmetrise(S_std_inv)).min()) - lam


def max_division_fraction(
    S: np.ndarray, prior: UnconstrainedPrior, *, eps_frac: float = EPS_FRAC
) -> float:
    """Largest `lam` in [0, 1] such that every direction retains >= `eps_frac` of the prior
    precision after division.

    Computed in prior-standardised coordinates, where the prior precision is the identity, so
    `eps_frac` means the same thing in every dimension regardless of its prior scale. This
    also bounds the resulting measurement covariance: no direction can exceed
    `1/eps_frac` times the prior variance.

    Because `eigmin(inv(S') - lam*I) = eigmin(inv(S')) - lam` is exactly linear in `lam`,
    the answer is closed-form — no search needed.
    """
    _m, S_std = _standardise(np.zeros(prior.n_dims), S, prior)
    base = float(np.linalg.eigvalsh(np.linalg.inv(S_std)).min())
    return float(np.clip(base - eps_frac, 0.0, 1.0))


def divide_prior(
    m: np.ndarray,
    S: np.ndarray,
    prior: UnconstrainedPrior,
    *,
    mode: str = "adaptive",
    eps_frac: float = EPS_FRAC,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Divide the NPE prior out of a Gaussian posterior summary.

    mode:
      "adaptive" — lam = the largest admissible fraction (default; see plan)
      "full"     — lam = 1, raising if that is not positive definite
      "none"     — lam = 0, i.e. the naive measurement-error form

    Returns (m_tilde, S_tilde, lam).
    """
    if mode not in DIVIDE_MODES:
        raise ValueError(f"mode must be one of {DIVIDE_MODES}, got {mode!r}")
    m = np.asarray(m, dtype=np.float64)
    S = _symmetrise(np.asarray(S, dtype=np.float64))

    if mode == "none":
        return m.copy(), S.copy(), 0.0

    m_std, S_std = _standardise(m, S, prior)
    S_std_inv = np.linalg.inv(S_std)

    if mode == "full":
        lam = 1.0
        got = _eigmin_std(S_std_inv, 1.0)
        if got <= eps_frac:
            raise ValueError(
                f"full prior division leaves only {got:.4g} of the prior precision in the "
                f"weakest direction (floor eps_frac={eps_frac:.4g}). Use mode='adaptive' "
                f"or mode='none' — see HIERARCHICAL_PLAN.md."
            )
    else:
        lam = max_division_fraction(S, prior, eps_frac=eps_frac)

    # Standardised prior is N(0, I), so the potential term is just inv(S')m' (the prior mean
    # contributes nothing) and the back-transform restores the raw-coordinate answer.
    Lam_std = _symmetrise(S_std_inv - lam * np.eye(prior.n_dims))
    S_tilde_std = _symmetrise(np.linalg.inv(Lam_std))
    m_tilde_std = S_tilde_std @ (S_std_inv @ m_std)
    m_tilde, S_tilde = _destandardise(m_tilde_std, S_tilde_std, prior)
    return m_tilde, S_tilde, float(lam)


def unit_stats(
    theta: np.ndarray,
    prior: UnconstrainedPrior,
    *,
    unit: str,
    mode: str = "adaptive",
    robust: bool = ROBUST_DEFAULT,
    eps_frac: float = EPS_FRAC,
    meta: dict | None = None,
) -> UnitStats:
    """Full stage-1 pipeline for one unit's natural-space posterior samples."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim != 2 or theta.shape[1] != prior.n_dims:
        raise ValueError(
            f"{unit}: expected (n_samples, {prior.n_dims}), got {theta.shape}"
        )

    z = to_unconstrained(theta, prior.kinds)
    m, S, n_trimmed = gaussian_summary(z, robust=robust)
    m_tilde, S_tilde, lam = divide_prior(
        m, S, prior, mode=mode, eps_frac=eps_frac
    )
    # Reported in standardised units: the fraction of prior precision surviving full
    # division in the weakest direction. Comparable across dimensions and across species.
    _ms, S_std = _standardise(m, S, prior)
    min_eig_full = _eigmin_std(np.linalg.inv(S_std), 1.0)
    eps = eps_frac

    info = dict(meta or {})
    info["var_ratio"] = np.diag(S) / prior.scale_arr ** 2
    return UnitStats(
        unit=unit,
        n_samples=int(len(z)),
        m=m,
        S=S,
        lam=lam,
        m_tilde=m_tilde,
        S_tilde=S_tilde,
        min_eig_full=float(min_eig_full),
        pd_full=bool(min_eig_full > eps),
        n_trimmed=n_trimmed,
        meta=info,
    )


def stage1_table(units: list[UnitStats], prior: UnconstrainedPrior) -> pd.DataFrame:
    """Tidy one row per unit: identifiers, lam, PD status, and m_tilde / sd per parameter.

    The full S_tilde matrices are NOT flattened in here — save those as a separate array so
    stage 2 reads them without parsing column names.
    """
    rows = []
    for u in units:
        r = dict(
            unit=u.unit, n_samples=u.n_samples, n_trimmed=u.n_trimmed,
            lam=u.lam, pd_full=u.pd_full, min_eig_full=u.min_eig_full,
        )
        for k, v in u.meta.items():
            if k == "var_ratio":
                continue
            r[k] = v
        for d, name in enumerate(prior.param_names):
            r[f"m_{name}"] = float(u.m[d])
            r[f"mt_{name}"] = float(u.m_tilde[d])
            r[f"sd_{name}"] = float(np.sqrt(u.S[d, d]))
            r[f"sdt_{name}"] = float(np.sqrt(u.S_tilde[d, d]))
            r[f"var_ratio_{name}"] = float(u.meta["var_ratio"][d])
        rows.append(r)
    return pd.DataFrame(rows)


def stage1_arrays(units: list[UnitStats]) -> tuple[np.ndarray, np.ndarray]:
    """Stack the stage-2 observations: (n_units, D) means and (n_units, D, D) covariances."""
    M = np.stack([u.m_tilde for u in units])
    C = np.stack([u.S_tilde for u in units])
    return M, C


def divide_summary(units: list[UnitStats]) -> dict:
    """Aggregate prior-division diagnostics, for the manifest. Never leave lam unreported."""
    lam = np.array([u.lam for u in units], dtype=float)
    pd_full = np.array([u.pd_full for u in units], dtype=bool)
    return dict(
        n_units=int(len(units)),
        frac_pd_full=float(pd_full.mean()) if len(units) else float("nan"),
        n_lam_below_1=int((lam < 0.999).sum()),
        lam_median=float(np.median(lam)) if len(units) else float("nan"),
        lam_p10=float(np.quantile(lam, 0.10)) if len(units) else float("nan"),
        lam_min=float(lam.min()) if len(units) else float("nan"),
        n_trimmed_total=int(sum(u.n_trimmed for u in units)),
    )
