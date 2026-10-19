"""phi -> unit z -> sessions, for one CohortDesign per cohort (or one design shared by all)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ..data_simulator import simulate_training_sessions_ar, trial_feature_dim
from ..hierarchical.transforms import to_constrained
from ..model_specs import select_model, simulation_overrides_for
from ..models.rt_choice_model import max_num_pulses
from ..run_config import RUN_CONFIG_PARAMS
from .design import PAD_GROUP, CohortDesign, stack_designs
from .hyperprior import CohortHyperprior


def sample_population(
    hp: CohortHyperprior, group_idx: np.ndarray, rng: np.random.Generator,
    phi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """group_idx (K, N) with PAD_GROUP for padding -> phi (K, d_phi), z (K, N, D); z is zero on padding."""
    group_idx = np.asarray(group_idx)
    K = group_idx.shape[0]
    phi = hp.sample(K, rng) if phi is None else np.asarray(phi, dtype=np.float64).reshape(K, hp.d_phi)
    mu, sigma = hp.split(phi)
    eps = rng.standard_normal((K,) + group_idx.shape[1:] + (hp.d_unit,))
    valid = group_idx != PAD_GROUP
    g = np.where(valid, group_idx, 0)
    z = np.take_along_axis(mu, g[..., None].repeat(hp.d_unit, -1), 1) + sigma[:, None, :] * eps
    return phi, np.where(valid[..., None], z, 0.0)


@torch.no_grad()
def simulate_cohorts(
    model_name: str,
    hp: CohortHyperprior,
    designs: CohortDesign | Sequence[CohortDesign],
    n_cohorts: int,
    *,
    seed: int,
    device: torch.device = torch.device("cpu"),
    phi: np.ndarray | None = None,
    t_bucket: int | None = 64,
) -> dict[str, np.ndarray]:
    """Simulate `n_cohorts` cohorts. x is (K, N_max, t_sim, trial_dim) float16, zero past each unit's
    n_trials and past each cohort's n_units. Units are simulated in buckets of their trial count
    rounded up to a multiple of `t_bucket` (None: every unit runs the full t_sim).
    """
    sim_fn, _prior, _names, _tag, ar = select_model(model_name)
    if not ar:
        raise ValueError(f"{model_name} is not an AR model")
    ov = simulation_overrides_for(model_name)
    cfg = RUN_CONFIG_PARAMS
    P = max_num_pulses()
    F = trial_feature_dim(P, ar=True)
    K = int(n_cohorts)
    if isinstance(designs, CohortDesign):
        designs = [designs] * K
    if len(designs) != K:
        raise ValueError(f"{len(designs)} designs for {K} cohorts")
    T = designs[0].t_sim
    if any(d.t_sim != T for d in designs):
        raise ValueError("all designs must share t_sim")
    layout = stack_designs(designs)
    N = layout["group_idx"].shape[1]

    rng = np.random.default_rng(seed)
    phi, z = sample_population(hp, layout["group_idx"], rng, phi)
    valid = layout["group_idx"] != PAD_GROUP                       # (K, N)
    n_trials = layout["n_trials"].astype(np.int64)
    theta = to_constrained(z[valid], hp.unit_prior.kinds)          # (M, D) over valid units
    nt_valid = n_trials[valid]
    step = T if t_bucket is None else int(t_bucket)
    t_run = np.minimum(-(-nt_valid // step) * step, T)

    x = np.zeros((K, N, T, F), dtype=np.float16)
    x_valid = np.zeros((valid.sum(), T, F), dtype=np.float16)
    for t_b in np.unique(t_run):
        sel = np.flatnonzero(t_run == t_b)
        _, xb = simulate_training_sessions_ar(
            None,
            num_sessions=len(sel),
            num_trials=int(t_b),
            simulate_batch_fn=sim_fn,
            device=device,
            mu_sensory=float(cfg.MU_SENSORY),
            p_success=cfg.P_SUCCESS_TRAIN_VALUES,
            P=P,
            log_rt=bool(cfg.LOG_RT_MANUALLY),
            seed=int(rng.integers(2**31)),
            theta=torch.as_tensor(theta[sel], dtype=torch.float32),
            warn_on_timeouts=False,
            pulse_generator_fn=ov.get("pulse_generator_fn"),
            p_success_per_trial_fn=ov.get("p_success_per_trial_fn"),
        )
        x_valid[sel, :t_b] = xb.reshape(len(sel), t_b, F).cpu().numpy()
    keep = np.arange(T)[None, :] < nt_valid[:, None]
    x[valid] = np.where(keep[..., None], x_valid, 0.0)
    return {"phi": phi.astype(np.float32), "z": z.astype(np.float32), "x": x, **layout}
