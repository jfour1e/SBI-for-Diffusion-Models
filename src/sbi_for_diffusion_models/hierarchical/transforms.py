"""Unconstrained-space transforms and prior extraction for the hierarchical model.

Every prior in `priors.py` is Normal in unconstrained space, pushed through Sigmoid
(bounded params), Exp (positive params), or nothing (the AR weights). The two-stage
hierarchical model of HIERARCHICAL_PLAN.md relies on that: with `z = T^-1(theta)` the NPE
training prior is exactly `N(mu0, Sigma0)` with Sigma0 diagonal and known, so the
per-unit likelihood `q(z) / pi(z)` is analytic.

The prior's (loc, scale) and per-dimension transform are ALWAYS read from the model spec
here, never hardcoded — mouse priors are retuned relative to marmoset/human, and anything
that assumes the marmoset numbers would silently corrupt mouse fits.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..model_specs import select_model

# Transform mapping unconstrained z -> natural theta, keyed by prior component class.
_KIND_OF_DIST = {
    "LogisticNormal": "sigmoid",   # z -> sigmoid(z) in (0, 1)
    "ExpNormal": "exp",            # z -> exp(z) in (0, inf)
    "Normal": "identity",          # z -> z
}
KINDS = ("sigmoid", "exp", "identity")

# Clipping applied when inverting a transform, so a posterior sample sitting exactly on a
# bound does not produce +/-inf. These are deliberately extreme: Task 1 measured zero
# samples anywhere near them for any real fit, so they are a safety net rather than a
# routine operation. If a run ever trips them in bulk, that is a red flag about the
# posterior, not something to widen away.
SIGMOID_EPS = 1e-9
EXP_FLOOR = 1e-12


@dataclass(frozen=True)
class UnconstrainedPrior:
    """The NPE training prior expressed in unconstrained space.

    Stores plain tuples rather than arrays so instances compare by value — which is what
    `same_scale_as` relies on to decide whether two species are comparable on the raw
    unconstrained scale.
    """

    model_name: str
    param_names: tuple[str, ...]
    loc: tuple[float, ...]
    scale: tuple[float, ...]
    kinds: tuple[str, ...]

    def __post_init__(self) -> None:
        n = len(self.param_names)
        if not (len(self.loc) == len(self.scale) == len(self.kinds) == n):
            raise ValueError(
                f"{self.model_name}: ragged prior spec — {n} names, {len(self.loc)} locs, "
                f"{len(self.scale)} scales, {len(self.kinds)} kinds"
            )
        if any(s <= 0 for s in self.scale):
            raise ValueError(f"{self.model_name}: non-positive prior scale in {self.scale}")
        bad = set(self.kinds) - set(KINDS)
        if bad:
            raise ValueError(f"{self.model_name}: unknown transform kinds {sorted(bad)}")

    @property
    def n_dims(self) -> int:
        return len(self.param_names)

    @property
    def loc_arr(self) -> np.ndarray:
        return np.asarray(self.loc, dtype=np.float64)

    @property
    def scale_arr(self) -> np.ndarray:
        return np.asarray(self.scale, dtype=np.float64)

    @property
    def cov(self) -> np.ndarray:
        """Sigma0, diagonal."""
        return np.diag(self.scale_arr ** 2)

    @property
    def precision(self) -> np.ndarray:
        """inv(Sigma0), diagonal."""
        return np.diag(1.0 / self.scale_arr ** 2)

    def index_of(self, name: str) -> int:
        return self.param_names.index(name)

    def subset(self, keep: "tuple[str, ...] | list[str]") -> "UnconstrainedPrior":
        """A prior over a subset of the dimensions, in `keep` order.

        Exists for the 6-dimensional sensitivity fit that drops `p_lapse`: the NPE prior is
        DIAGONAL, so its marginal over any subset of dimensions is exactly the same family
        with those entries removed. Nothing is approximated here. The corresponding
        posterior summary is the matching sub-block of `(m, S)`, i.e. the Gaussian marginal
        — which is why the drop has to happen before the prior division, not after.
        """
        keep = tuple(keep)
        missing = [k for k in keep if k not in self.param_names]
        if missing:
            raise ValueError(f"{self.model_name}: unknown parameters {missing}")
        if not keep:
            raise ValueError(f"{self.model_name}: cannot subset to zero dimensions")
        idx = [self.param_names.index(k) for k in keep]
        return UnconstrainedPrior(
            model_name=self.model_name,
            param_names=keep,
            loc=tuple(self.loc[i] for i in idx),
            scale=tuple(self.scale[i] for i in idx),
            kinds=tuple(self.kinds[i] for i in idx),
        )

    def subset_indices(self, keep: "tuple[str, ...] | list[str]") -> np.ndarray:
        """Column indices of `keep` within this prior's parameter order."""
        return np.array([self.param_names.index(k) for k in keep], dtype=int)

    def same_scale_as(self, other: "UnconstrainedPrior") -> bool:
        """Whether two priors put parameters on the same unconstrained scale.

        Ignores `model_name`. Raw cross-species contrasts are only meaningful when this is
        True — marmoset and human share `build_prior_theta_lapse_noleak_ar`, mice do not.
        """
        return (
            self.param_names == other.param_names
            and self.kinds == other.kinds
            and np.allclose(self.loc_arr, other.loc_arr)
            and np.allclose(self.scale_arr, other.scale_arr)
        )

    def describe(self) -> str:
        return ", ".join(
            f"{n}~N({l:g},{s:g})[{k}]"
            for n, l, s, k in zip(self.param_names, self.loc, self.scale, self.kinds)
        )


def unconstrained_prior(model_name: str) -> UnconstrainedPrior:
    """Extract the unconstrained-space prior for `model_name` from the model registry.

    Raises if any prior component is not Normal-in-unconstrained-space, since the whole
    two-stage approach depends on that and silently proceeding would be worse than failing.
    """
    _sim_fn, prior, param_names, _tag, _ar = select_model(model_name)
    dists = getattr(prior, "dists", None)
    if dists is None:
        raise RuntimeError(
            f"{model_name}: prior has no `.dists`; expected an sbi MultipleIndependent"
        )
    loc, scale, kinds = [], [], []
    for dim, dist in enumerate(dists):
        cls = type(dist).__name__
        if cls not in _KIND_OF_DIST:
            raise RuntimeError(
                f"{model_name}: prior component {dim} is {cls}, which is not Normal in "
                f"unconstrained space. The hierarchical model assumes it is — see "
                f"HIERARCHICAL_PLAN.md."
            )
        kinds.append(_KIND_OF_DIST[cls])
        loc.append(float(np.asarray(dist.loc).ravel()[0]))
        scale.append(float(np.asarray(dist.scale).ravel()[0]))
    return UnconstrainedPrior(
        model_name=model_name,
        param_names=tuple(param_names),
        loc=tuple(loc),
        scale=tuple(scale),
        kinds=tuple(kinds),
    )


def to_unconstrained(theta: np.ndarray, kinds) -> np.ndarray:
    """Natural theta -> unconstrained z. Inverse of the prior's transform per dimension."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim != 2:
        raise ValueError(f"expected (n_samples, D), got shape {theta.shape}")
    kinds = tuple(kinds)
    if theta.shape[1] != len(kinds):
        raise ValueError(f"theta has {theta.shape[1]} dims but {len(kinds)} kinds given")

    z = np.empty_like(theta)
    for d, kind in enumerate(kinds):
        x = theta[:, d]
        if kind == "sigmoid":
            x = np.clip(x, SIGMOID_EPS, 1.0 - SIGMOID_EPS)
            z[:, d] = np.log(x) - np.log1p(-x)
        elif kind == "exp":
            z[:, d] = np.log(np.clip(x, EXP_FLOOR, None))
        else:
            z[:, d] = x
    return z


def to_constrained(z: np.ndarray, kinds) -> np.ndarray:
    """Unconstrained z -> natural theta. Inverse of `to_unconstrained`."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"expected (n_samples, D), got shape {z.shape}")
    kinds = tuple(kinds)
    if z.shape[1] != len(kinds):
        raise ValueError(f"z has {z.shape[1]} dims but {len(kinds)} kinds given")

    theta = np.empty_like(z)
    for d, kind in enumerate(kinds):
        if kind == "sigmoid":
            # expit, written to avoid overflow for large negative z
            theta[:, d] = np.where(
                z[:, d] >= 0,
                1.0 / (1.0 + np.exp(-np.clip(z[:, d], -700, 700))),
                np.exp(np.clip(z[:, d], -700, 700))
                / (1.0 + np.exp(np.clip(z[:, d], -700, 700))),
            )
        elif kind == "exp":
            theta[:, d] = np.exp(z[:, d])
        else:
            theta[:, d] = z[:, d]
    return theta


def prior_logpdf(z: np.ndarray, prior: UnconstrainedPrior) -> np.ndarray:
    """log pi(z) for the diagonal-Gaussian unconstrained prior. Shape (n_samples,)."""
    z = np.atleast_2d(np.asarray(z, dtype=np.float64))
    mu, sd = prior.loc_arr, prior.scale_arr
    return (
        -0.5 * (((z - mu) / sd) ** 2).sum(axis=1)
        - np.log(sd).sum()
        - 0.5 * prior.n_dims * np.log(2.0 * np.pi)
    )
