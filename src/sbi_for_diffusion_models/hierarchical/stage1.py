"""Stage 1: turn per-unit NPE posterior samples into hierarchical-model observations.

Each unit's posterior is summarised in unconstrained space as `N(m, S)` and the NPE
prior is divided out with fraction `lam`:

    Lambda(lam) = inv(S) - lam * inv(Sigma0)
    h(lam)      = inv(S) @ m - lam * inv(Sigma0) @ mu0
    S_tilde     = inv(Lambda)          m_tilde = S_tilde @ h

`lam = 1` is full division; `lam = 0` leaves `(m_tilde, S_tilde) = (m, S)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .transforms import UnconstrainedPrior, to_unconstrained

# Minimum fraction of prior precision kept after division in every direction
# (in prior-standardised coordinates).
EPS_FRAC = 0.25

# Robust covariance: drop samples beyond this many robust SDs from the median on any dimension.
TRIM_SD = 6.0

ROBUST_DEFAULT = True
# If trimming would leave fewer samples than this, use the raw covariance.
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
    # `var_ratio` (per-dim posterior/prior variance) plus caller-supplied identifiers
    meta: dict = field(default_factory=dict, repr=False)


def _symmetrise(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def gaussian_summary(
    z: np.ndarray, *, robust: bool = ROBUST_DEFAULT, trim_sd: float = TRIM_SD
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (m, S, n_trimmed) for unconstrained samples, optionally MAD-trimmed first."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"expected (n_samples, D), got {z.shape}")
    if len(z) < 2:
        raise ValueError(f"need >=2 samples to form a covariance, got {len(z)}")

    n_trimmed = 0
    if robust:
        med = np.median(z, axis=0)
        mad = np.median(np.abs(z - med), axis=0) * 1.4826
        mad = np.where(mad > 0, mad, np.inf)
        keep = (np.abs(z - med) / mad < trim_sd).all(axis=1)
        if keep.sum() >= MIN_SAMPLES_AFTER_TRIM:
            n_trimmed = int(len(z) - keep.sum())
            z = z[keep]

    m = z.mean(axis=0)
    S = _symmetrise(np.atleast_2d(np.cov(z, rowvar=False)))
    return m, S, n_trimmed


def _standardise(m: np.ndarray, S: np.ndarray, prior: UnconstrainedPrior):
    """Map to coordinates where the NPE prior is N(0, I)."""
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
    """Largest `lam` in [0, 1] keeping >= `eps_frac` of the (standardised) prior precision
    in every direction; closed form since eigmin(inv(S') - lam*I) = eigmin(inv(S')) - lam."""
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
      "adaptive" — lam = the largest admissible fraction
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
    """One row per unit: identifiers, lam, PD status, and m / m_tilde / sd per parameter."""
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
    """Aggregate prior-division diagnostics for the manifest."""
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
