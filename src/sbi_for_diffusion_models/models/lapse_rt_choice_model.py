from __future__ import annotations
from typing import Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from ..run_config import RUN_CONFIG_PARAMS, T_MAX, PULSE_INTERVAL
cfg = RUN_CONFIG_PARAMS

from .rt_choice_model import (
    max_num_pulses,
    as_pulse_tensor,
    generate_pulses_torch,
    _ou_transition_params,
    _insert_zero_lam,
    apply_ar_bias_to_a0,
    _run_fine_ou_loop,
)

# Lapses route whole trials past the accumulator; the accumulator itself is shared.
_run_fine_ou_loop_lapse = _run_fine_ou_loop


def _sample_lapse_observations(
    n_trials: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
    rt_max: Optional[float] = None,
) -> Tuple[Tensor, Tensor]:
    if n_trials == 0:
        return (
            torch.empty((0,), device=device, dtype=dtype),
            torch.empty((0,), device=device, dtype=torch.int64),
        )

    eps = 1e-6
    upper = float(T_MAX if rt_max is None else rt_max)
    upper = max(eps, upper - eps)

    rt = torch.rand((n_trials,), device=device, generator=generator, dtype=dtype) * upper
    choice = torch.randint(
        low=0,
        high=2,
        size=(n_trials,),
        device=device,
        generator=generator,
        dtype=torch.int64,
    )
    return rt, choice


def simulate_rt_choice_batch_lapse(
    theta: Tensor,
    *,
    mu_sensory: float,
    pulse_sides: Optional[Union[Tensor, np.ndarray]] = None,
    p_success: Union[float, Tensor] = cfg.P_SUCCESS,
    pulse_generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Simulate pulse-based RT/choice trials with a lapse mode.

    theta columns: [a0_frac, lam, v, B, tau, p_lapse].
    Lapse trials are marked hit=True so they are never retried.
    """
    if theta.ndim == 1:
        theta = theta.view(1, -1)
    if theta.shape[-1] != 6:
        raise ValueError(f"Expected theta shape (N,6) or (6,), got {tuple(theta.shape)}")

    device = theta.device
    dtype = torch.float32
    theta = theta.to(dtype=dtype)

    N = theta.shape[0]
    a0_frac = theta[:, 0].clamp(0.0, 1.0)
    lam = theta[:, 1].abs()
    v = theta[:, 2].abs()
    B = theta[:, 3].abs().clamp_min(1e-6)
    tau = theta[:, 4].clamp(0.0, float(T_MAX) - 1e-6)
    p_lapse = theta[:, 5].clamp(0.0, 1.0)

    P_max = max_num_pulses()
    delta = float(PULSE_INTERVAL)

    if pulse_sides is None:
        s = generate_pulses_torch(
            n_trials=N,
            n_pulses=P_max,
            p_success=p_success,
            device=device,
            dtype=dtype,
            generator=pulse_generator,
        )
    else:
        s = as_pulse_tensor(pulse_sides, device=device, dtype=dtype)
        if s.shape[0] == 1 and N > 1:
            s = s.expand(N, -1)
        if s.shape[0] != N:
            raise ValueError(f"pulse_sides first dim must match N={N} (or be 1), got {s.shape[0]}")
        if s.shape[1] < P_max:
            raise ValueError(f"pulse_sides has P={s.shape[1]} but needs at least {P_max} for T_MAX.")
        s = s[:, :P_max]

    dt_internal = float(getattr(cfg, "DT_INTERNAL", 0.01))

    is_lapse = torch.rand(
        (N,), device=device, generator=pulse_generator, dtype=dtype
    ) < p_lapse

    rt = torch.empty((N,), device=device, dtype=dtype)
    choice = torch.empty((N,), device=device, dtype=torch.int64)
    hit = torch.empty((N,), device=device, dtype=torch.bool)

    non_lapse_idx = (~is_lapse).nonzero(as_tuple=False).squeeze(1)
    if non_lapse_idx.numel() > 0:
        idx = non_lapse_idx

        hit_nl, choice_nl, decision_time_nl = _run_fine_ou_loop_lapse(
            a0_frac=a0_frac[idx],
            lam=lam[idx],
            v=v[idx],
            B=B[idx],
            tau=tau[idx],
            s=s[idx],
            mu_sensory=float(mu_sensory),
            dt_internal=dt_internal,
            pulse_interval=delta,
            T_MAX=float(T_MAX),
        )

        rt_nl = (tau[idx] + decision_time_nl).clamp(1e-6, float(T_MAX))
        rt[idx] = rt_nl
        choice[idx] = choice_nl
        hit[idx] = hit_nl

    lapse_idx = is_lapse.nonzero(as_tuple=False).squeeze(1)
    if lapse_idx.numel() > 0:
        idx = lapse_idx

        rt_l, choice_l = _sample_lapse_observations(
            int(idx.numel()),
            device=device,
            dtype=dtype,
            generator=pulse_generator,
            rt_max=float(T_MAX),
        )

        rt[idx] = rt_l.clamp(1e-6, float(T_MAX))
        choice[idx] = choice_l
        hit[idx] = True

    x = torch.stack([rt, choice.to(dtype)], dim=-1)
    return x, hit, s


def simulate_rt_choice_batch_lapse_noleak(
    theta: Tensor,
    *,
    mu_sensory: float,
    pulse_sides: Optional[Union[Tensor, np.ndarray]] = None,
    p_success: Union[float, Tensor] = cfg.P_SUCCESS,
    pulse_generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """No-leak variant: theta = [a0, v, B, tau, p_lapse]. Equivalent to lam=0."""
    if theta.ndim == 1:
        theta = theta.view(1, -1)
    if theta.shape[-1] != 5:
        raise ValueError(f"Expected theta shape (N,5) or (5,), got {tuple(theta.shape)}")
    return simulate_rt_choice_batch_lapse(
        _insert_zero_lam(theta),
        mu_sensory=mu_sensory,
        pulse_sides=pulse_sides,
        p_success=p_success,
        pulse_generator=pulse_generator,
    )


def simulate_rt_choice_batch_lapse_ar(
    theta: Tensor,
    *,
    mu_sensory: float,
    pulse_sides: Optional[Union[Tensor, np.ndarray]] = None,
    p_success: Union[float, Tensor] = cfg.P_SUCCESS,
    pulse_generator: Optional[torch.Generator] = None,
    prev_choice_signed: Optional[Tensor] = None,
    prev_outcome_signed: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Lapse + AR: theta = [a0, lam, v, B, tau, p_lapse, w_corr, w_err]."""
    if theta.ndim == 1:
        theta = theta.view(1, -1)
    if theta.shape[-1] != 8:
        raise ValueError(f"Expected theta shape (N,8) or (8,), got {tuple(theta.shape)}")

    device = theta.device
    dtype = torch.float32
    theta = theta.to(dtype=dtype)
    N = theta.shape[0]

    if prev_choice_signed is None:
        prev_choice_signed = torch.zeros((N,), device=device, dtype=dtype)
    if prev_outcome_signed is None:
        prev_outcome_signed = torch.zeros((N,), device=device, dtype=dtype)

    a0_eff = apply_ar_bias_to_a0(
        theta[:, 0].clamp(0.0, 1.0),
        theta[:, 6],
        theta[:, 7],
        prev_choice_signed.to(device=device, dtype=dtype),
        prev_outcome_signed.to(device=device, dtype=dtype),
    )

    theta_inner = torch.stack(
        [a0_eff, theta[:, 1], theta[:, 2], theta[:, 3], theta[:, 4], theta[:, 5]],
        dim=1,
    )
    return simulate_rt_choice_batch_lapse(
        theta_inner,
        mu_sensory=mu_sensory,
        pulse_sides=pulse_sides,
        p_success=p_success,
        pulse_generator=pulse_generator,
    )


def simulate_rt_choice_batch_lapse_noleak_ar(
    theta: Tensor,
    *,
    mu_sensory: float,
    pulse_sides: Optional[Union[Tensor, np.ndarray]] = None,
    p_success: Union[float, Tensor] = cfg.P_SUCCESS,
    pulse_generator: Optional[torch.Generator] = None,
    prev_choice_signed: Optional[Tensor] = None,
    prev_outcome_signed: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """No-leak + lapse + AR: theta = [a0, v, B, tau, p_lapse, w_corr, w_err]."""
    if theta.ndim == 1:
        theta = theta.view(1, -1)
    if theta.shape[-1] != 7:
        raise ValueError(f"Expected theta shape (N,7) or (7,), got {tuple(theta.shape)}")
    return simulate_rt_choice_batch_lapse_ar(
        _insert_zero_lam(theta),
        mu_sensory=mu_sensory,
        pulse_sides=pulse_sides,
        p_success=p_success,
        pulse_generator=pulse_generator,
        prev_choice_signed=prev_choice_signed,
        prev_outcome_signed=prev_outcome_signed,
    )
