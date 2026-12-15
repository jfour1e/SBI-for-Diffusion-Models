"""Population parameters phi and their prior, in standardized unconstrained units.

For unit parameter d with v2 prior N(loc_d, scale_d) in unconstrained space:
  mu[g, d]  = loc_d + scale_d * m[g, d],   m[g, d] ~ N(0, MU_SD)
  sigma_d   = scale_d * exp(s_d),          s_d     ~ N(log SIGMA_MEDIAN_FRAC, SIGMA_LOG_SD)
  z[i, d]   ~ N(mu[group(i), d], sigma_d)
phi = [m (G*D, group-major), s (D)].
`overrides` replaces, per unit parameter, the m prior N(0, MU_SD) with N(mu_loc, mu_sd) and the
s prior with N(sigma_log_loc, sigma_log_sd); a 7-tuple also replaces the s_session prior with
N(session_log_loc, session_log_sd).

With `session_level`, units are sessions nested in animals:
  z_animal[a, d]  ~ N(mu[group(a), d], sigma_d)
  z[i, d]         = z_animal[animal(i), d] + sigma_session_d * t_i,  t_i ~ StudentT(session_df) or N(0, 1)
  sigma_session_d = scale_d * exp(s_session_d),  s_session_d ~ N(log SIGMA_MEDIAN_FRAC, SIGMA_LOG_SD)
phi = [m (G*D), s (D), s_session (D)].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..hierarchical.transforms import UnconstrainedPrior, unconstrained_prior

MU_SD = 0.6
SIGMA_MEDIAN_FRAC = 0.5
SIGMA_LOG_SD = 0.5

# name -> ((param, mu_loc, mu_sd, sigma_log_loc, sigma_log_sd[, session_log_loc, session_log_sd]), ...)
HYPERPRIOR_PRESETS: dict[str, tuple[tuple, ...]] = {
    "default": (),
    "plapse_wide": (("p_lapse", -2.0, 1.2, 0.3, 0.6),),
    "mouse_wide": (
        ("a0", 0.0, 0.6, -0.4, 0.7, -0.69, 0.6),
        ("v", -0.8, 1.0, -0.5, 0.6, -0.9, 0.6),
        ("B", -0.8, 0.8, -0.69, 0.5, -0.9, 0.6),
        ("tau", 0.8, 0.8, -0.69, 0.5, -1.2, 0.6),
        ("p_lapse", -2.0, 1.2, 0.3, 0.6, -0.69, 0.5),
        ("w_corr", 0.2, 0.8, -0.69, 0.5, -1.0, 0.6),
        ("w_err", 0.0, 0.6, -1.0, 0.7, -1.1, 0.6),
    ),
    "marmoset_wide": (
        ("v", -0.7, 0.9, -0.2, 0.6, -0.3, 0.6),
        ("tau", 0.3, 0.6, 0.0, 0.7, 0.0, 0.7),
        ("p_lapse", -2.0, 1.2, 0.3, 0.6, 0.0, 0.6),
    ),
}


@dataclass(frozen=True)
class CohortHyperprior:
    unit_prior: UnconstrainedPrior
    n_groups: int
    groups: tuple[str, ...]
    mu_sd: float = MU_SD
    sigma_median_frac: float = SIGMA_MEDIAN_FRAC
    sigma_log_sd: float = SIGMA_LOG_SD
    overrides: tuple[tuple, ...] = ()
    session_level: bool = False
    session_df: float | None = 4.0

    @classmethod
    def for_model(cls, model_name: str, groups: tuple[str, ...], **kw) -> "CohortHyperprior":
        kw["overrides"] = tuple(tuple(o) for o in kw.get("overrides", ()))
        hp = cls(unconstrained_prior(model_name), len(groups), tuple(groups), **kw)
        unknown = {o[0] for o in hp.overrides} - set(hp.unit_prior.param_names)
        if unknown:
            raise ValueError(f"overrides name unknown parameters {sorted(unknown)}")
        return hp

    def _per_param(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        D = self.d_unit
        mu_loc, mu_sd = np.zeros(D), np.full(D, self.mu_sd)
        s_loc, s_sd = np.full(D, math.log(self.sigma_median_frac)), np.full(D, self.sigma_log_sd)
        names = list(self.unit_prior.param_names)
        for name, ml, ms, sl, ss, *_ in self.overrides:
            d = names.index(name)
            mu_loc[d], mu_sd[d], s_loc[d], s_sd[d] = ml, ms, sl, ss
        return mu_loc, mu_sd, s_loc, s_sd

    @property
    def d_unit(self) -> int:
        return self.unit_prior.n_dims

    @property
    def d_phi(self) -> int:
        return (self.n_groups + 1 + int(self.session_level)) * self.d_unit

    def phi_names(self) -> list[str]:
        names = [f"mu[{g}].{p}" for g in self.groups for p in self.unit_prior.param_names]
        names += [f"log_sigma.{p}" for p in self.unit_prior.param_names]
        if self.session_level:
            names += [f"log_sigma_session.{p}" for p in self.unit_prior.param_names]
        return names

    def _session_prior(self) -> tuple[np.ndarray, np.ndarray]:
        D = self.d_unit
        loc, sd = np.full(D, math.log(self.sigma_median_frac)), np.full(D, self.sigma_log_sd)
        names = list(self.unit_prior.param_names)
        for o in self.overrides:
            if len(o) == 7:
                d = names.index(o[0])
                loc[d], sd[d] = o[5], o[6]
        return loc, sd

    def phi_loc(self) -> np.ndarray:
        mu_loc, _, s_loc, _ = self._per_param()
        parts = [np.tile(mu_loc, self.n_groups), s_loc]
        if self.session_level:
            parts.append(self._session_prior()[0])
        return np.concatenate(parts)

    def phi_scale(self) -> np.ndarray:
        _, mu_sd, _, s_sd = self._per_param()
        parts = [np.tile(mu_sd, self.n_groups), s_sd]
        if self.session_level:
            parts.append(self._session_prior()[1])
        return np.concatenate(parts)

    def torch_prior(self, device="cpu") -> torch.distributions.Distribution:
        loc = torch.as_tensor(self.phi_loc(), dtype=torch.float32, device=device)
        scale = torch.as_tensor(self.phi_scale(), dtype=torch.float32, device=device)
        return torch.distributions.Independent(torch.distributions.Normal(loc, scale), 1)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.phi_loc() + self.phi_scale() * rng.standard_normal((n, self.d_phi))

    def split(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """phi (K, d_phi) -> (mu (K, G, D), sigma (K, D)) in unconstrained units."""
        phi = np.atleast_2d(phi)
        K, G, D = phi.shape[0], self.n_groups, self.d_unit
        loc, scale = self.unit_prior.loc_arr, self.unit_prior.scale_arr
        m = phi[:, : G * D].reshape(K, G, D)
        s = phi[:, G * D: (G + 1) * D]
        return loc + scale * m, scale * np.exp(s)

    def split_session(self, phi: np.ndarray) -> np.ndarray:
        """phi (K, d_phi) -> sigma_session (K, D) in unconstrained units."""
        if not self.session_level:
            raise ValueError("hyperprior has no session level")
        phi = np.atleast_2d(phi)
        G, D = self.n_groups, self.d_unit
        return self.unit_prior.scale_arr * np.exp(phi[:, (G + 1) * D: (G + 2) * D])

    def standardize_units(self, z: np.ndarray) -> np.ndarray:
        return (z - self.unit_prior.loc_arr) / self.unit_prior.scale_arr
