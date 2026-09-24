"""Compare real pulse-sequence statistics with the training pulse generator.

Reports how often the net pulse sign agrees with the correct side, over the full
sequence and over the bins before the subject's RT, for real data and for
simulated sequences using the same per-trial perceived-bin counts.

Usage: PYTHONPATH=src .venv/bin/python scripts/ppc_absolute_level_check.py
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
import torch

from sbi_for_diffusion_models.model_specs import simulation_overrides_for
from sbi_for_diffusion_models.models.rt_choice_model import (
    generate_pulses_human_torch, generate_pulses_torch, sample_p_success_human_cascade,
)
from sbi_for_diffusion_models.run_config import PULSE_INTERVAL, RUN_CONFIG_PARAMS, T_MAX

cfg = RUN_CONFIG_PARAMS
P_MAX = int(float(T_MAX) / float(PULSE_INTERVAL))
OUTDIR = os.environ.get("OUTDIR", "hierarchical/behaviour_vs_params")
N_SIM = int(os.environ.get("N_SIM", "200000"))


def real_stats(species: str) -> dict:
    from scripts.behaviour_ppc_group import build_human_units, build_marmoset_units
    units = build_human_units() if species == "human" else build_marmoset_units()
    pulses = np.concatenate([u["pulses"] for u in units], axis=0)
    corr_r = np.concatenate([u["correct_right"] for u in units])
    rt = np.concatenate([u["rt"] for u in units])
    obs_corr = np.concatenate([u["correct"] for u in units])
    net = pulses.sum(axis=1)
    kmax = np.minimum(np.floor(rt / float(PULSE_INTERVAL)).astype(int), P_MAX)
    mask = np.arange(P_MAX)[None, :] < kmax[:, None]
    net_p = (pulses * mask).sum(axis=1)
    tgt = np.where(corr_r, 1.0, -1.0)
    return dict(
        source="real", species=species, n_trials=int(len(net)),
        n_bins_presented=float(np.mean([len(str(x)) for x in []]) if False else np.nan),
        mean_perceived_bins=float(kmax.mean()),
        frac_net_zero_perceived=float((net_p == 0).mean()),
        _k=kmax,
        frac_net_agrees_correct=float((np.sign(net) == tgt).mean()),
        frac_net_agrees_perceived=float((np.sign(net_p) == tgt).mean()),
        frac_net_zero=float((net == 0).mean()),
        mean_abs_net=float(np.abs(net).mean()),
        mean_abs_net_perceived=float(np.abs(net_p).mean()),
        observed_accuracy=float(obs_corr.mean()),
    )


def train_stats(species: str, k: np.ndarray | None = None) -> dict:
    """`k`: per-trial number of perceived bins (from the real data)."""
    gen = torch.Generator(); gen.manual_seed(0)
    N_SIM_ = len(k) if k is not None else N_SIM
    if species == "human":
        p = sample_p_success_human_cascade(N_SIM_, device=torch.device("cpu"), generator=gen)
        pulses, correct = generate_pulses_human_torch(
            n_trials=N_SIM_, n_pulses=P_MAX, p_success=p, device=torch.device("cpu"),
            dtype=torch.float32, generator=gen, return_correct_side=True)
    else:
        vals = torch.tensor(list(cfg.P_SUCCESS_TRAIN_VALUES))
        p = vals[torch.randint(0, len(vals), (N_SIM_,), generator=gen)]
        pulses, correct = generate_pulses_torch(
            n_trials=N_SIM_, n_pulses=P_MAX, p_success=p, device=torch.device("cpu"),
            dtype=torch.float32, generator=gen, return_correct_side=True)
    pn = pulses.numpy()
    net = pn.sum(axis=1)
    tgt = np.where(correct.numpy() > 0, 1.0, -1.0)
    out = dict(
        source="training_generator", species=species, n_trials=N_SIM_,
        frac_net_agrees_correct=float((np.sign(net) == tgt).mean()),
        frac_net_agrees_perceived=np.nan, frac_net_zero=float((net == 0).mean()),
        mean_abs_net=float(np.abs(net).mean()), mean_abs_net_perceived=np.nan,
        observed_accuracy=np.nan, n_bins_presented=float(P_MAX),
        mean_perceived_bins=(float(k.mean()) if k is not None else np.nan),
    )
    if k is not None:
        m = np.arange(P_MAX)[None, :] < k[:, None]
        netp = (pn * m).sum(axis=1)
        out["frac_net_agrees_perceived"] = float((np.sign(netp) == tgt).mean())
        out["mean_abs_net_perceived"] = float(np.abs(netp).mean())
        out["frac_net_zero_perceived"] = float((netp == 0).mean())
    return out


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    rows = []
    for sp in ("human", "marmoset"):
        r = real_stats(sp)
        k = r.pop("_k")
        rows.append(r)
        rows.append(train_stats(sp, k))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTDIR, "ppc_absolute_level_check.csv"), index=False)
    with pd.option_context("display.width", 250):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
