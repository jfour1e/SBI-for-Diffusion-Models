"""Human PPC on the real stimuli: RT-distribution shape and a one-parameter sweep.

Bins past the presented pulse string are re-drawn from the trial's own p_R.

MODE=shape   observed vs predicted RT quantiles, SD and accuracy by difficulty (|p_R - 0.5|)
MODE=sweep   posterior-mean theta with one parameter scaled/set over a grid

Usage:
  PYTHONPATH=src OMP_NUM_THREADS=4 MODE=shape N_UNITS=111 R_PPC=4 \
    .venv/bin/python scripts/human_rt_shape_and_sweep.py
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch

torch.distributions.Distribution.set_default_validate_args(False)

import sys
sys.path.insert(0, os.getcwd())   # so `scripts.` imports resolve when run as a file

from sbi_for_diffusion_models.model_specs import model_spec
from sbi_for_diffusion_models.run_config import (
    MAX_TIMEOUT_TRIES, PULSE_INTERVAL, RUN_CONFIG_PARAMS, T_MAX,
)
from scripts.human_ppc_stimulus_diagnosis import build_human_units, P_MAX

cfg = RUN_CONFIG_PARAMS
MODE = os.environ.get("MODE", "shape")
R_PPC = int(os.environ.get("R_PPC", "4"))
SEED = int(os.environ.get("SEED", "0"))
N_UNITS = int(os.environ.get("N_UNITS", "0"))
THREADS = int(os.environ.get("OMP_NUM_THREADS", "4"))
OUTDIR = os.environ.get("OUTDIR", "hierarchical/human_accuracy_misfit")
PARAMS = ("a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err")
MODEL = "lapse_noleak_ar_human_v2"


def simulate_trials(units, sim_fn, theta_uR, gen, *, extend=True):
    """theta_uR: (U, R, 7). Returns per-trial (U, R, Tmax) rt / ok / timeout arrays."""
    U = len(units)
    Ts = np.array([len(u["rt"]) for u in units])
    Tmax = int(Ts.max())
    order = np.argsort(-Ts)                      # long sessions first
    units = [units[i] for i in order]
    theta_uR = theta_uR[order]
    Ts = Ts[order]
    pulses = np.zeros((U, Tmax, P_MAX), np.float32)
    nsh = np.zeros((U, Tmax), np.int64)
    pr = np.zeros((U, Tmax), np.float32); pl = np.zeros((U, Tmax), np.float32)
    cr = np.zeros((U, Tmax), bool)
    for j, u in enumerate(units):
        T = Ts[j]
        pulses[j, :T] = u["pulses"]; nsh[j, :T] = u["n_shown"]
        pr[j, :T] = u["p_r"]; pl[j, :T] = u["p_l"]; cr[j, :T] = u["correct_right"]
    th = torch.from_numpy(theta_uR.reshape(U * R_PPC, theta_uR.shape[2]).astype(np.float32))
    pul = torch.from_numpy(pulses); nshT = torch.from_numpy(nsh)
    pRT = torch.from_numpy(pr); pLT = torch.from_numpy(pl); crT = torch.from_numpy(cr)
    prev_c = torch.zeros(U * R_PPC); prev_o = torch.zeros(U * R_PPC)
    rt_out = np.full((U, R_PPC, Tmax), np.nan, np.float32)
    ok_out = np.full((U, R_PPC, Tmax), np.nan, np.float32)
    to_out = np.zeros((U, R_PPC, Tmax), np.float32)
    kidx = torch.arange(P_MAX).view(1, -1)
    for t in range(Tmax):
        n_act = int((Ts > t).sum())
        if n_act == 0:
            break
        B = n_act * R_PPC
        p_t = pul[:n_act, t, :].repeat_interleave(R_PPC, dim=0).clone()
        if extend:
            n_t = nshT[:n_act, t].repeat_interleave(R_PPC).view(-1, 1)
            pr_t = pRT[:n_act, t].repeat_interleave(R_PPC).view(-1, 1)
            pl_t = pLT[:n_act, t].repeat_interleave(R_PPC).view(-1, 1)
            fill = kidx >= n_t
            new = ((torch.rand((B, P_MAX), generator=gen) < pr_t).float()
                   - (torch.rand((B, P_MAX), generator=gen) < pl_t).float())
            p_t = torch.where(fill, new, p_t)
        x, hit, _ = sim_fn(th[:B], mu_sensory=float(cfg.MU_SENSORY), pulse_sides=p_t,
                           p_success=float(cfg.P_SUCCESS), pulse_generator=gen,
                           prev_choice_signed=prev_c[:B], prev_outcome_signed=prev_o[:B])
        rt_t = x[:, 0].clone(); ch_r = x[:, 1] >= 0.5; bad = ~hit
        for _ in range(int(MAX_TIMEOUT_TRIES)):
            idx = bad.nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                break
            x2, h2, _ = sim_fn(th[:B][idx], mu_sensory=float(cfg.MU_SENSORY),
                               pulse_sides=p_t[idx], p_success=float(cfg.P_SUCCESS),
                               pulse_generator=gen, prev_choice_signed=prev_c[:B][idx],
                               prev_outcome_signed=prev_o[:B][idx])
            got = h2.nonzero(as_tuple=True)[0]; rows = idx[got]
            rt_t[rows] = x2[got, 0]; ch_r[rows] = x2[got, 1] >= 0.5
            bad = bad.clone(); bad[rows] = False
        if bool(bad.any()):
            rt_t[bad] = float(T_MAX)
            ch_r[bad] = torch.randint(0, 2, (int(bad.sum()),), generator=gen).bool()
        tgt = crT[:n_act, t].unsqueeze(1).expand(n_act, R_PPC).reshape(-1)
        ok = (ch_r == tgt).float()
        rt_out[:n_act, :, t] = rt_t.view(n_act, R_PPC).numpy()
        ok_out[:n_act, :, t] = ok.view(n_act, R_PPC).numpy()
        to_out[:n_act, :, t] = bad.float().view(n_act, R_PPC).numpy()
        prev_c[:B] = torch.where(ch_r, 1.0, -1.0)
        prev_o[:B] = torch.where(ok > 0.5, 1.0, -1.0)
        if B < len(prev_c):
            prev_c[B:] = 0.0; prev_o[B:] = 0.0
    inv = np.argsort(order)
    return rt_out[inv], ok_out[inv], to_out[inv], [units[i] for i in inv]


def post_mean(units) -> np.ndarray:
    return np.stack([np.load(u["post"]).astype(np.float64).mean(axis=0) for u in units])


def main() -> None:
    torch.set_num_threads(THREADS)
    os.makedirs(OUTDIR, exist_ok=True)
    sim_fn = model_spec(MODEL)[0]
    units = build_human_units()
    if N_UNITS:
        keep = np.random.default_rng(7).permutation(len(units))[:N_UNITS]
        units = [units[i] for i in sorted(keep)]
    print(f"{len(units)} subjects, {sum(len(u['rt']) for u in units)} trials", flush=True)
    pm = post_mean(units)

    if MODE == "shape":
        rng = np.random.default_rng(SEED)
        theta = np.stack([np.load(u["post"]).astype(np.float32)[
            rng.integers(0, len(np.load(u["post"])), size=R_PPC)] for u in units])
        gen = torch.Generator(); gen.manual_seed(SEED)
        t0 = time.time()
        rt, ok, to, units = simulate_trials(units, sim_fn, theta, gen)
        print(f"sim {time.time()-t0:.0f}s", flush=True)
        # pooled trial-level arrays
        obs_rt = np.concatenate([u["rt"] for u in units])
        obs_ok = np.concatenate([u["correct"] for u in units])
        diff = np.concatenate([np.abs(u["p_r"] - 0.5) for u in units])
        Ts = [len(u["rt"]) for u in units]
        sim_rt = np.concatenate([rt[i, :, :Ts[i]].reshape(-1) for i in range(len(units))])
        sim_ok = np.concatenate([ok[i, :, :Ts[i]].reshape(-1) for i in range(len(units))])
        sim_diff = np.concatenate([np.tile(np.abs(units[i]["p_r"] - 0.5), R_PPC)
                                   for i in range(len(units))])
        qs = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        rows = [dict(source="observed", n=len(obs_rt), accuracy=float(obs_ok.mean()),
                     mean_rt=float(obs_rt.mean()), sd_rt=float(obs_rt.std(ddof=1)),
                     **{f"q{q}": float(np.percentile(obs_rt, q)) for q in qs},
                     frac_gt5=float((obs_rt > 5).mean()),
                     lattice_frac=float((np.minimum((obs_rt / .25) % 1,
                                                    1 - (obs_rt / .25) % 1) < 0.04).mean())),
                dict(source="ppc_extended", n=len(sim_rt), accuracy=float(sim_ok.mean()),
                     mean_rt=float(sim_rt.mean()), sd_rt=float(sim_rt.std(ddof=1)),
                     **{f"q{q}": float(np.percentile(sim_rt, q)) for q in qs},
                     frac_gt5=float((sim_rt > 5).mean()),
                     lattice_frac=float((np.minimum((sim_rt / .25) % 1,
                                                    1 - (sim_rt / .25) % 1) < 0.04).mean()))]
        pd.DataFrame(rows).to_csv(os.path.join(OUTDIR, "rt_shape_pooled.csv"), index=False)
        # by difficulty
        bins = np.array([-0.001, 0.05, 0.15, 0.25, 0.5001])
        lab = ["|pR-.5|<=.05 (50/50)", ".05-.15 (60/40)", ".15-.25 (70/30)", ">.25 (90/10)"]
        drows = []
        for b in range(4):
            mo = (diff > bins[b]) & (diff <= bins[b + 1])
            ms = (sim_diff > bins[b]) & (sim_diff <= bins[b + 1])
            drows.append(dict(difficulty=lab[b], n_obs=int(mo.sum()), n_sim=int(ms.sum()),
                              obs_acc=float(obs_ok[mo].mean()) if mo.any() else np.nan,
                              ppc_acc=float(sim_ok[ms].mean()) if ms.any() else np.nan,
                              obs_mean_rt=float(obs_rt[mo].mean()) if mo.any() else np.nan,
                              ppc_mean_rt=float(sim_rt[ms].mean()) if ms.any() else np.nan,
                              obs_sd_rt=float(obs_rt[mo].std(ddof=1)) if mo.sum() > 1 else np.nan,
                              ppc_sd_rt=float(sim_rt[ms].std(ddof=1)) if ms.sum() > 1 else np.nan,
                              obs_q90=float(np.percentile(obs_rt[mo], 90)) if mo.any() else np.nan,
                              ppc_q90=float(np.percentile(sim_rt[ms], 90)) if ms.any() else np.nan))
        pd.DataFrame(drows).to_csv(os.path.join(OUTDIR, "rt_shape_by_difficulty.csv"),
                                   index=False)
        np.savez_compressed(os.path.join(OUTDIR, "rt_shape_trials.npz"),
                            obs_rt=obs_rt, sim_rt=sim_rt, obs_ok=obs_ok, sim_ok=sim_ok,
                            obs_diff=diff, sim_diff=sim_diff)
        print(pd.DataFrame(rows).to_string(index=False))
        print(pd.DataFrame(drows).to_string(index=False))
        return

    # ---- sweep -----------------------------------------------------------
    grids = {
        "a0": ("set", [0.35, 0.42, 0.5, 0.58, 0.65]),
        "v": ("mul", [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]),
        "B": ("mul", [0.5, 0.75, 1.0, 1.5, 2.0]),
        "tau": ("mul", [0.5, 0.75, 1.0, 1.25, 1.5]),
        "p_lapse": ("set", [0.0, 0.01, 0.02, 0.05, 0.10]),
        "w_corr": ("set", [0.0]),
        "w_err": ("set", [0.0]),
        # scale v and B together (equivalent to dividing the diffusion noise by the factor)
        "vB_joint": ("mul", [1.0, 1.25, 1.5, 2.0, 3.0]),
        "BASELINE": ("mul", [1.0]),
    }
    only = os.environ.get("SWEEP_PARAMS", "")
    if only:
        grids = {k: v for k, v in grids.items() if k in only.split(",")}
    rows = []
    outp = os.path.join(OUTDIR, "param_sweep.csv")
    for pname, (kind, levels) in grids.items():
        for lev in levels:
            th = np.repeat(pm[:, None, :], R_PPC, axis=1).astype(np.float32)
            if pname == "vB_joint":
                th[:, :, PARAMS.index("v")] *= lev
                th[:, :, PARAMS.index("B")] *= lev
            elif pname != "BASELINE":
                pi = PARAMS.index(pname)
                th[:, :, pi] = (lev if kind == "set" else th[:, :, pi] * lev)
            gen = torch.Generator(); gen.manual_seed(SEED)
            t0 = time.time()
            rt, ok, to, u2 = simulate_trials(units, sim_fn, th, gen)
            Ts = [len(u["rt"]) for u in u2]
            acc = np.array([ok[i, :, :Ts[i]].mean() for i in range(len(u2))])
            sd = np.array([np.nanmean(rt[i, :, :Ts[i]].std(axis=1, ddof=1))
                           for i in range(len(u2))])
            mrt = np.array([rt[i, :, :Ts[i]].mean() for i in range(len(u2))])
            rows.append(dict(param=pname, kind=kind, level=lev,
                             ppc_accuracy=float(acc.mean()), ppc_sd_rt=float(sd.mean()),
                             ppc_mean_rt=float(mrt.mean()),
                             obs_accuracy=float(np.mean([u["correct"].mean() for u in u2])),
                             obs_sd_rt=float(np.mean([u["rt"].std(ddof=1) for u in u2])),
                             obs_mean_rt=float(np.mean([u["rt"].mean() for u in u2])),
                             frac_timeout=float(np.mean([to[i, :, :Ts[i]].mean()
                                                         for i in range(len(u2))])),
                             secs=round(time.time() - t0, 1)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(outp, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
