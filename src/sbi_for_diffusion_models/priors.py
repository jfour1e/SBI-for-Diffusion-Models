"""Prior distributions for the RT-choice model (LogisticNormal / ExpNormal wrappers usable with sbi)."""
from __future__ import annotations

import torch
from torch.distributions import (
    Distribution,
    Normal,
    TransformedDistribution,
    constraints,
)


def _ar_marginal() -> Normal:
    """Normal(0, 0.25) prior for w_corr / w_err."""
    return Normal(torch.tensor([0.0]), torch.tensor([0.25]))
from torch.distributions.transforms import ExpTransform, SigmoidTransform
from sbi.utils import MultipleIndependent


class _SbiCompatibleTransformed(Distribution):
    """TransformedDistribution wrapper that survives ``MultipleIndependent.to(device)`` (loc/scale stored as tensor attrs)."""

    has_rsample = True

    # Subclasses set _transform
    _transform: torch.distributions.Transform

    def __init__(self, loc, scale, validate_args=None):
        self.loc = loc
        self.scale = scale
        self._inner = TransformedDistribution(
            Normal(loc, scale), self._transform
        )
        super().__init__(
            self._inner.batch_shape, self._inner.event_shape, validate_args
        )

    def rsample(self, sample_shape=torch.Size()):
        return self._inner.rsample(sample_shape)

    def sample(self, sample_shape=torch.Size()):
        return self._inner.sample(sample_shape)

    def log_prob(self, value):
        return self._inner.log_prob(value)


class LogisticNormal(_SbiCompatibleTransformed):
    """Normal in unconstrained space → Sigmoid → (0, 1)."""

    arg_constraints = {"loc": constraints.real, "scale": constraints.positive}
    support = constraints.unit_interval
    _transform = SigmoidTransform()


class ExpNormal(_SbiCompatibleTransformed):
    """Normal in unconstrained space → Exp → (0, ∞)."""

    arg_constraints = {"loc": constraints.real, "scale": constraints.positive}
    support = constraints.positive
    _transform = ExpTransform()


def build_prior_theta() -> Distribution:
    """Prior over theta = [a0, lam, v, B, tau]."""
    return MultipleIndependent(
        [
            LogisticNormal(torch.tensor([0.0]), torch.tensor([0.5])),   # a0  ∈ (0,1)
            ExpNormal(torch.tensor([-1.5]), torch.tensor([0.35])),      # lam ∈ (0,∞)
            ExpNormal(torch.tensor([0.0]), torch.tensor([0.5])),        # v   ∈ (0,∞)
            ExpNormal(torch.tensor([1.0]), torch.tensor([0.35])),       # B   ∈ (0,∞)
            LogisticNormal(torch.tensor([0.0]), torch.tensor([1.5])),   # tau ∈ (0,1)
        ]
    )

def build_prior_theta_lapse() -> Distribution:
    """Prior over theta = [a0, lam, v, B, tau, p_lapse]."""
    return MultipleIndependent(
        [
            LogisticNormal(torch.tensor([0.0]), torch.tensor([0.5])),   # a0  ∈ (0,1)
            ExpNormal(torch.tensor([-1.5]), torch.tensor([0.35])),      # lam ∈ (0,∞)
            ExpNormal(torch.tensor([0.0]), torch.tensor([0.5])),        # v   ∈ (0,∞)
            ExpNormal(torch.tensor([1.0]), torch.tensor([0.35])),       # B   ∈ (0,∞)
            LogisticNormal(torch.tensor([0.0]), torch.tensor([1.5])),   # tau ∈ (0,1)
            LogisticNormal(torch.tensor([-3.0]), torch.tensor([0.7])), # lapse ∈ (0,1)
        ]
    )


def build_prior_theta_noleak() -> Distribution:
    """Prior over theta = [a0, v, B, tau] (no leak)."""
    return MultipleIndependent(
        [
            LogisticNormal(torch.tensor([0.0]), torch.tensor([0.5])),   # a0  ∈ (0,1)
            ExpNormal(torch.tensor([0.0]), torch.tensor([0.5])),        # v   ∈ (0,∞)
            ExpNormal(torch.tensor([1.0]), torch.tensor([0.35])),       # B   ∈ (0,∞)
            LogisticNormal(torch.tensor([0.0]), torch.tensor([1.5])),   # tau ∈ (0,1)
        ]
    )


def build_prior_theta_lapse_noleak() -> Distribution:
    """Prior over theta = [a0, v, B, tau, p_lapse] (no leak)."""
    return MultipleIndependent(
        [
            LogisticNormal(torch.tensor([0.0]), torch.tensor([0.5])),   # a0  ∈ (0,1)
            ExpNormal(torch.tensor([0.0]), torch.tensor([0.5])),        # v   ∈ (0,∞)
            ExpNormal(torch.tensor([1.0]), torch.tensor([0.35])),       # B   ∈ (0,∞)
            LogisticNormal(torch.tensor([0.0]), torch.tensor([1.5])),   # tau ∈ (0,1)
            LogisticNormal(torch.tensor([-3.0]), torch.tensor([0.7])),  # lapse ∈ (0,1)
        ]
    )


def build_prior_theta_ar() -> Distribution:
    """Prior over theta = [a0, lam, v, B, tau, w_corr, w_err]."""
    return MultipleIndependent(
        [
            LogisticNormal(torch.tensor([0.0]), torch.tensor([0.5])),
            ExpNormal(torch.tensor([-1.5]), torch.tensor([0.35])),
            ExpNormal(torch.tensor([0.0]), torch.tensor([0.5])),
            ExpNormal(torch.tensor([1.0]), torch.tensor([0.35])),
            LogisticNormal(torch.tensor([0.0]), torch.tensor([1.5])),
            _ar_marginal(),  # w_corr
            _ar_marginal(),  # w_err
        ]
    )


def build_prior_theta_noleak_ar() -> Distribution:
    """Prior over theta = [a0, v, B, tau, w_corr, w_err]."""
    return MultipleIndependent(
        [
            LogisticNormal(torch.tensor([0.0]), torch.tensor([0.5])),
            ExpNormal(torch.tensor([0.0]), torch.tensor([0.5])),
            ExpNormal(torch.tensor([1.0]), torch.tensor([0.35])),
            LogisticNormal(torch.tensor([0.0]), torch.tensor([1.5])),
            _ar_marginal(),
            _ar_marginal(),
        ]
    )


def build_prior_theta_lapse_ar() -> Distribution:
    """Prior over theta = [a0, lam, v, B, tau, p_lapse, w_corr, w_err]."""
    return MultipleIndependent(
        [
            LogisticNormal(torch.tensor([0.0]), torch.tensor([0.5])),
            ExpNormal(torch.tensor([-1.5]), torch.tensor([0.35])),
            ExpNormal(torch.tensor([0.0]), torch.tensor([0.5])),
            ExpNormal(torch.tensor([1.0]), torch.tensor([0.35])),
            LogisticNormal(torch.tensor([0.0]), torch.tensor([1.5])),
            LogisticNormal(torch.tensor([-3.0]), torch.tensor([0.7])),
            _ar_marginal(),
            _ar_marginal(),
        ]
    )


def build_prior_theta_lapse_noleak_ar() -> Distribution:
    """Prior over theta = [a0, v, B, tau, p_lapse, w_corr, w_err]."""
    return MultipleIndependent(
        [
            LogisticNormal(torch.tensor([0.0]), torch.tensor([0.5])),
            ExpNormal(torch.tensor([0.0]), torch.tensor([0.5])),
            ExpNormal(torch.tensor([1.0]), torch.tensor([0.35])),
            LogisticNormal(torch.tensor([0.0]), torch.tensor([1.5])),
            LogisticNormal(torch.tensor([-3.0]), torch.tensor([0.7])),
            _ar_marginal(),
            _ar_marginal(),
        ]
    )


# ---- mouse priors (v1) ----

def _mouse_a0() -> Distribution:
    return LogisticNormal(torch.tensor([0.0]), torch.tensor([0.5]))


def _mouse_v() -> Distribution:
    return ExpNormal(torch.tensor([-1.2]), torch.tensor([0.5]))


def _mouse_B() -> Distribution:
    return ExpNormal(torch.tensor([0.4]), torch.tensor([0.35]))


def _mouse_tau() -> Distribution:
    return LogisticNormal(torch.tensor([-1.95]), torch.tensor([0.5]))


def _mouse_p_lapse() -> Distribution:
    return LogisticNormal(torch.tensor([-3.0]), torch.tensor([0.7]))


def build_prior_theta_lapse_noleak_mouse() -> Distribution:
    """Mouse prior over theta = [a0, v, B, tau, p_lapse] (no leak + lapse)."""
    return MultipleIndependent(
        [_mouse_a0(), _mouse_v(), _mouse_B(), _mouse_tau(), _mouse_p_lapse()]
    )


def build_prior_theta_lapse_noleak_ar_mouse() -> Distribution:
    """Mouse prior over theta = [a0, v, B, tau, p_lapse, w_corr, w_err]."""
    return MultipleIndependent(
        [
            _mouse_a0(), _mouse_v(), _mouse_B(), _mouse_tau(), _mouse_p_lapse(),
            _ar_marginal(),  # w_corr
            _ar_marginal(),  # w_err
        ]
    )


# ---- prior versions ----
# v1: the hand-set builders above. v2: per-species (loc, scale) transcribed from
# prior_v2/prior_v2_spec.json (derivation in scripts/derive_prior_v2.py).
PRIOR_VERSIONS = ("v1", "v2")

# kind of unconstrained->natural link, per parameter name
PARAM_KINDS = {
    "a0": "sigmoid",
    "lam": "exp",
    "v": "exp",
    "B": "exp",
    "tau": "sigmoid",
    "p_lapse": "sigmoid",
    "w_corr": "identity",
    "w_err": "identity",
}

# (loc, scale) in unconstrained space, per species, per parameter.
PRIOR_SPEC_V2: dict[str, dict[str, tuple[float, float]]] = {
    "marmoset": {
        "a0":      (0.0497, 0.7044),
        "v":       (-1.3042, 0.3946),
        "B":       (1.3276, 0.4256),
        "tau":     (0.9623, 0.8954),
        "p_lapse": (-2.6519, 1.1662),
        "w_corr":  (0.0734, 0.1250),
        "w_err":   (0.0130, 0.1250),
    },
    "human": {
        "a0":      (0.0063, 0.2500),
        "v":       (-0.5803, 0.5490),
        "B":       (1.1241, 0.6584),
        "tau":     (0.1072, 1.5531),
        "p_lapse": (-3.6957, 0.8169),
        "w_corr":  (0.0484, 0.1250),
        "w_err":   (-0.0771, 0.2130),
    },
    "mouse": {
        "a0":      (0.0572, 0.6910),
        "v":       (-1.5585, 0.5000),
        "B":       (0.4819, 0.3500),
        "tau":     (-1.8344, 0.5000),
        "p_lapse": (-3.9828, 0.7000),
        "w_corr":  (0.1132, 0.1250),
        "w_err":   (0.0575, 0.1250),
    },
}

PRIOR_SPEC_V2_SPECIES = tuple(PRIOR_SPEC_V2)


def _marginal(kind: str, loc: float, scale: float) -> Distribution:
    """One unconstrained-Normal prior component with the requested link."""
    lt = torch.tensor([float(loc)])
    st = torch.tensor([float(scale)])
    if kind == "sigmoid":
        return LogisticNormal(lt, st)
    if kind == "exp":
        return ExpNormal(lt, st)
    if kind == "identity":
        return Normal(lt, st)
    raise ValueError(f"unknown link kind {kind!r}")


def build_prior_v2(species: str, param_names) -> Distribution:
    """Build the v2 prior for `species` over `param_names`, in that order."""
    if species not in PRIOR_SPEC_V2:
        raise ValueError(
            f"Unknown species {species!r} for prior v2; "
            f"options: {sorted(PRIOR_SPEC_V2)}"
        )
    spec = PRIOR_SPEC_V2[species]
    missing = [p for p in param_names if p not in spec]
    if missing:
        raise ValueError(
            f"prior v2 for {species} has no marginal for {missing}; "
            f"available: {sorted(spec)}"
        )
    return MultipleIndependent(
        [_marginal(PARAM_KINDS[p], *spec[p]) for p in param_names]
    )


_AR_PARAMS = ("a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err")
_NOAR_PARAMS = ("a0", "v", "B", "tau", "p_lapse")


def build_prior_theta_lapse_noleak_ar_v2_marmoset() -> Distribution:
    """v2 marmoset prior over [a0, v, B, tau, p_lapse, w_corr, w_err]."""
    return build_prior_v2("marmoset", _AR_PARAMS)


def build_prior_theta_lapse_noleak_ar_v2_human() -> Distribution:
    """v2 human prior over [a0, v, B, tau, p_lapse, w_corr, w_err]."""
    return build_prior_v2("human", _AR_PARAMS)


def build_prior_theta_lapse_noleak_v2_marmoset() -> Distribution:
    """v2 marmoset prior over [a0, v, B, tau, p_lapse] (no AR)."""
    return build_prior_v2("marmoset", _NOAR_PARAMS)


def build_prior_theta_lapse_noleak_v2_human() -> Distribution:
    """v2 human prior over [a0, v, B, tau, p_lapse] (no AR)."""
    return build_prior_v2("human", _NOAR_PARAMS)


def build_prior_theta_lapse_noleak_ar_v2_mouse() -> Distribution:
    """v2 mouse prior over [a0, v, B, tau, p_lapse, w_corr, w_err]."""
    return build_prior_v2("mouse", _AR_PARAMS)


def build_prior_theta_lapse_noleak_v2_mouse() -> Distribution:
    """v2 mouse prior over [a0, v, B, tau, p_lapse] (no AR)."""
    return build_prior_v2("mouse", _NOAR_PARAMS)
