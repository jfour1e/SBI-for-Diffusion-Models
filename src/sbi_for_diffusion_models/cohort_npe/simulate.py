"""phi -> unit z -> sessions, for one CohortDesign per cohort (or one design shared by all)."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

from ..data_simulator import simulate_training_sessions_ar, trial_feature_dim
from ..hierarchical.transforms import to_constrained
from ..model_specs import select_model, simulation_overrides_for
from ..models.rt_choice_model import max_num_pulses
from ..run_config import RUN_CONFIG_PARAMS
from .design import PAD_GROUP, CohortDesign, stack_designs
from .design_animal import PAD_ANIMAL, AnimalCohortDesign, stack_animal_designs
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


def sample_population_animal(
    hp: CohortHyperprior, animal_group_idx: np.ndarray, session_animal_idx: np.ndarray,
    rng: np.random.Generator, phi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """animal_group_idx (K, A), session_animal_idx (K, S) -> phi (K, d_phi), z_animal (K, A, D),
    z (K, S, D) per session; zero on padding."""
    phi, z_animal = sample_population(hp, animal_group_idx, rng, phi)
    sigma_s = hp.split_session(phi)                                 # (K, D)
    session_animal_idx = np.asarray(session_animal_idx)
    valid = session_animal_idx != PAD_ANIMAL
    a = np.where(valid, session_animal_idx, 0)
    shape = session_animal_idx.shape + (hp.d_unit,)
    if hp.session_df is None:
        t = rng.standard_normal(shape)
    else:
        t = rng.standard_t(hp.session_df, shape)
    z = np.take_along_axis(z_animal, a[..., None].repeat(hp.d_unit, -1), 1) + sigma_s[:, None, :] * t
    return phi, z_animal, np.where(valid[..., None], z, 0.0)


def _simulate_units(
    model_name: str, theta: np.ndarray, n_trials: np.ndarray, T: int, *, rng: np.random.Generator,
    device: torch.device, t_bucket: int | None, p_success=None, p_success_per_trial_fn=None,
) -> tuple[np.ndarray, int]:
    """theta (M, D) constrained, n_trials (M,) -> x (M, T, F) float16, zero past n_trials; returns (x, F).
    `p_success_per_trial_fn` defaults to the model's override."""
    sim_fn, _prior, _names, _tag, ar = select_model(model_name)
    if not ar:
        raise ValueError(f"{model_name} is not an AR model")
    ov = simulation_overrides_for(model_name)
    if p_success_per_trial_fn is None:
        p_success_per_trial_fn = ov.get("p_success_per_trial_fn")
    cfg = RUN_CONFIG_PARAMS
    P = max_num_pulses()
    F = trial_feature_dim(P, ar=True)
    step = T if t_bucket is None else int(t_bucket)
    t_run = np.minimum(-(-n_trials // step) * step, T)
    x = np.zeros((len(theta), T, F), dtype=np.float16)
    for t_b in np.unique(t_run):
        sel = np.flatnonzero(t_run == t_b)
        _, xb = simulate_training_sessions_ar(
            None,
            num_sessions=len(sel),
            num_trials=int(t_b),
            simulate_batch_fn=sim_fn,
            device=device,
            mu_sensory=float(cfg.MU_SENSORY),
            p_success=cfg.P_SUCCESS_TRAIN_VALUES if p_success is None else p_success,
            P=P,
            log_rt=bool(cfg.LOG_RT_MANUALLY),
            seed=int(rng.integers(2**31)),
            theta=torch.as_tensor(theta[sel], dtype=torch.float32),
            warn_on_timeouts=False,
            pulse_generator_fn=ov.get("pulse_generator_fn"),
            p_success_per_trial_fn=p_success_per_trial_fn,
        )
        x[sel, :t_b] = xb.reshape(len(sel), t_b, F).cpu().numpy()
    keep = np.arange(T)[None, :] < n_trials[:, None]
    return np.where(keep[..., None], x, 0.0), F


@torch.no_grad()
def simulate_animal_cohorts(
    model_name: str,
    hp: CohortHyperprior,
    designs: AnimalCohortDesign | Sequence[AnimalCohortDesign],
    n_cohorts: int,
    *,
    seed: int,
    p_success: float | None | Sequence[float | None],
    p_success_per_trial_fn: Callable | None | Sequence[Callable | None] = None,
    device: torch.device = torch.device("cpu"),
    phi: np.ndarray | None = None,
    t_bucket: int | None = 64,
) -> dict[str, np.ndarray]:
    """Three-level cohorts: x is (K, S_max, t_sim, trial_dim) over sessions; `z` is per session,
    `z_animal` per animal. `p_success` / `p_success_per_trial_fn` are shared or per cohort."""
    K = int(n_cohorts)
    if isinstance(designs, AnimalCohortDesign):
        designs = [designs] * K
    if len(designs) != K:
        raise ValueError(f"{len(designs)} designs for {K} cohorts")
    T = designs[0].t_sim
    if any(d.t_sim != T for d in designs):
        raise ValueError("all designs must share t_sim")
    layout = stack_animal_designs(designs)
    rng = np.random.default_rng(seed)
    phi, z_animal, z = sample_population_animal(hp, layout["animal_group_idx"], layout["session_animal_idx"], rng, phi)
    valid = layout["session_animal_idx"] != PAD_ANIMAL                 # (K, S)
    n_trials = layout["n_trials"].astype(np.int64)
    ps = list(p_success) if isinstance(p_success, Sequence) else [p_success] * K
    fns = list(p_success_per_trial_fn) if isinstance(p_success_per_trial_fn, Sequence) else [p_success_per_trial_fn] * K
    if len(ps) != K or len(fns) != K:
        raise ValueError(f"per-cohort tasks must have length {K}")
    tasks = list(zip(ps, fns))
    x = None
    for task in dict.fromkeys(tasks):
        sel = valid & np.array([t == task for t in tasks])[:, None]
        p, fn = task
        xs, F = _simulate_units(model_name, to_constrained(z[sel], hp.unit_prior.kinds),
                                n_trials[sel], T, rng=rng, device=device, t_bucket=t_bucket,
                                p_success=None if p is None else float(p), p_success_per_trial_fn=fn)
        if x is None:
            x = np.zeros(valid.shape + (T, F), dtype=np.float16)
        x[sel] = xs
    return {"phi": phi.astype(np.float32), "z": z.astype(np.float32),
            "z_animal": z_animal.astype(np.float32), "x": x, **layout}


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
    K = int(n_cohorts)
    if isinstance(designs, CohortDesign):
        designs = [designs] * K
    if len(designs) != K:
        raise ValueError(f"{len(designs)} designs for {K} cohorts")
    T = designs[0].t_sim
    if any(d.t_sim != T for d in designs):
        raise ValueError("all designs must share t_sim")
    layout = stack_designs(designs)
    rng = np.random.default_rng(seed)
    phi, z = sample_population(hp, layout["group_idx"], rng, phi)
    valid = layout["group_idx"] != PAD_GROUP                       # (K, N)
    theta = to_constrained(z[valid], hp.unit_prior.kinds)          # (M, D) over valid units
    n_trials = layout["n_trials"].astype(np.int64)
    x_valid, F = _simulate_units(model_name, theta, n_trials[valid], T, rng=rng, device=device, t_bucket=t_bucket)
    x = np.zeros(valid.shape + (T, F), dtype=np.float16)
    x[valid] = x_valid
    return {"phi": phi.astype(np.float32), "z": z.astype(np.float32), "x": x, **layout}
