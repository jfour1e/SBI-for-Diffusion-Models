"""Attribute simulated behavioural group differences to individual parameters.

Simulates from stage-2 group-mean draws on a shared pool of real pulse sequences, for arms:
  full      : non-reference group's mean vector
  minus_<p> : same, with <p> replaced by the reference group's value
  only_<p>  : reference vector with only <p> taken from the group

Usage:
  PYTHONPATH=src OMP_NUM_THREADS=12 .venv/bin/python scripts/param_swap_decomposition.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

torch.distributions.Distribution.set_default_validate_args(False)

from sbi_for_diffusion_models.hierarchical.transforms import to_constrained
from sbi_for_diffusion_models.model_specs import model_spec
from sbi_for_diffusion_models.run_config import (
    MAX_TIMEOUT_TRIES, PULSE_INTERVAL, RUN_CONFIG_PARAMS, T_MAX,
)

cfg = RUN_CONFIG_PARAMS
P_MAX = int(float(T_MAX) / float(PULSE_INTERVAL))

OUTDIR = os.environ.get("OUTDIR", "hierarchical/behaviour_vs_params")
N_DRAWS = int(os.environ.get("N_DRAWS", "20"))
N_SESS = int(os.environ.get("N_SESS", "25"))
N_TRIALS = int(os.environ.get("N_TRIALS", "100"))
SEED = int(os.environ.get("SEED", "0"))
THREADS = int(os.environ.get("OMP_NUM_THREADS", "12"))
PARAMS = ["a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"]
STATS = ["accuracy", "mean_rt", "sd_rt", "mean_log_rt"]

MARM_CSV = "/projectnb/ssmsvi/rsenne/data_marmoset/marmoset_data.csv.gz"
HUMAN_CSV = "ALLspecies_trials_FINAL.csv.gz"


def group_mean_draws(species: str):
    """(group, stage) -> (n_draws, 7) unconstrained group-mean vectors, + kinds."""
    import arviz as az
    from sbi_for_diffusion_models.hierarchical.spec import spec_for
    fit = ("hierarchical/human_v2ann_student_t" if species == "human"
           else "hierarchical/marmoset_v2ann2_student_t")
    t = az.from_netcdf(os.path.join(fit, "trace.nc"))
    post = t.posterior
    man = pd.read_json(os.path.join(fit, "manifest.json"), typ="series")
    labels = list(man["group_labels"])
    ref = man["reference_group"]
    mu = post["mu_group"].values.reshape(-1, len(labels), len(PARAMS))
    out = {}
    if "beta_stage" in post:
        bs = post["beta_stage"].values.reshape(-1, len(man["stage_labels"]), len(PARAMS))
        bg = post["beta_gxs"].values.reshape(-1, len(labels),
                                             len(man["stage_labels"]), len(PARAMS))
        # engagement held at the cohort mean
        eng = pd.read_csv("group_outputs_sessions_v2ann2/all_sessions.csv").engaged.mean()
        bc = post["beta_cov"].values.reshape(-1, 1, len(PARAMS))[:, 0, :] * float(eng)
        for gi, g in enumerate(labels):
            for si, s in enumerate(man["stage_labels"]):
                out[(g, s)] = mu[:, gi, :] + bs[:, si, :] + bg[:, gi, si, :] + bc
    else:
        for gi, g in enumerate(labels):
            out[(g, "ALL")] = mu[:, gi, :]
    kinds = spec_for(species).prior().kinds
    return out, labels, ref, kinds


def trial_pool(species: str, stage: str | None, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """`n` real trials (pulses, correct_right) sampled from the observed data."""
    from scripts.behaviour_ppc_group import marmoset_pulses, human_pulses  # noqa
    if species == "marmoset":
        df = _MARM_CACHE[0]
        d = df[df.stage == stage] if stage not in (None, "ALL") else df
        idx = rng.choice(len(d), size=n, replace=len(d) < n)
        return _MARM_CACHE[1][d.index.to_numpy()[idx]], \
            (d.correct_side.to_numpy() == "right")[idx]
    df, pl = _HUM_CACHE
    idx = rng.choice(len(df), size=n, replace=len(df) < n)
    return pl[idx], (df.correct_side.to_numpy() == "right")[idx]


_MARM_CACHE = None
_HUM_CACHE = None


def load_pools() -> None:
    global _MARM_CACHE, _HUM_CACHE
    from scripts.behaviour_ppc_group import (
        build_human_units, marmoset_pulses, human_pulses, CONF,
    )
    units = pd.read_csv(CONF["marmoset"]["units_csv"])
    keep = set(zip(units.animal, units.stage, units.session_datetime))
    df = pd.read_csv(MARM_CSV, compression="infer",
                     dtype={"flashes_left": str, "flashes_right": str})
    df = df.rename(columns={"name": "animal"})
    df = df[[k in keep for k in zip(df.animal, df.stage, df.session_datetime)]]
    df = df.reset_index(drop=True)
    _MARM_CACHE = (df, marmoset_pulses(df))
    hu = build_human_units()
    import numpy as _np
    _HUM_CACHE = (
        pd.DataFrame({"correct_side": _np.where(
            _np.concatenate([u["correct_right"] for u in hu]), "right", "left")}),
        _np.concatenate([u["pulses"] for u in hu], axis=0),
    )


def simulate_configs(theta_nat: np.ndarray, pulses: np.ndarray, corr_r: np.ndarray,
                     sim_fn, gen: torch.Generator) -> np.ndarray:
    """theta_nat (C, 7) -> (C, 4) summaries, all configs on identical stimuli.

    pulses (N_SESS, N_TRIALS, P_MAX), corr_r (N_SESS, N_TRIALS).
    """
    C = theta_nat.shape[0]
    B = C * N_SESS
    th = torch.from_numpy(np.repeat(theta_nat.astype(np.float32), N_SESS, axis=0))
    prev_c = torch.zeros(B)
    prev_o = torch.zeros(B)
    rt_all = torch.empty((C, N_SESS, N_TRIALS))
    ok_all = torch.empty((C, N_SESS, N_TRIALS))
    pul = torch.from_numpy(pulses.astype(np.float32))
    cr = torch.from_numpy(corr_r)
    for t in range(N_TRIALS):
        p_t = pul[:, t, :].repeat(C, 1)
        x, hit, _ = sim_fn(th, mu_sensory=float(cfg.MU_SENSORY), pulse_sides=p_t,
                           p_success=float(cfg.P_SUCCESS), pulse_generator=gen,
                           prev_choice_signed=prev_c, prev_outcome_signed=prev_o)
        rt_t = x[:, 0].clone()
        ch_r = x[:, 1] >= 0.5
        bad = ~hit
        for _ in range(int(MAX_TIMEOUT_TRIES)):
            idx = bad.nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                break
            x2, hit2, _ = sim_fn(th[idx], mu_sensory=float(cfg.MU_SENSORY),
                                 pulse_sides=p_t[idx], p_success=float(cfg.P_SUCCESS),
                                 pulse_generator=gen, prev_choice_signed=prev_c[idx],
                                 prev_outcome_signed=prev_o[idx])
            got = hit2.nonzero(as_tuple=True)[0]
            rows = idx[got]
            rt_t[rows] = x2[got, 0]
            ch_r[rows] = x2[got, 1] >= 0.5
            bad = bad.clone(); bad[rows] = False
        if bool(bad.any()):
            rt_t[bad] = float(T_MAX)
            ch_r[bad] = torch.randint(0, 2, (int(bad.sum()),), generator=gen).bool()
        tgt = cr[:, t].repeat(C)
        ok = (ch_r == tgt).to(torch.float32)
        rt_all[:, :, t] = rt_t.view(C, N_SESS)
        ok_all[:, :, t] = ok.view(C, N_SESS)
        prev_c = torch.where(ch_r, 1.0, -1.0)
        prev_o = torch.where(ok > 0.5, 1.0, -1.0)
    rt = rt_all.numpy().reshape(C, -1)
    ok = ok_all.numpy().reshape(C, -1)
    return np.column_stack([ok.mean(1), rt.mean(1), rt.std(1, ddof=1),
                            np.log(np.maximum(rt, 1e-6)).mean(1)])


def main() -> None:
    torch.set_num_threads(THREADS)
    os.makedirs(OUTDIR, exist_ok=True)
    load_pools()
    rows = []
    for species in ("human", "marmoset"):
        gmd, labels, ref, kinds = group_mean_draws(species)
        sim_fn = model_spec("lapse_noleak_ar_human_v2" if species == "human"
                            else "lapse_noleak_ar_v2")[0]
        stages = sorted({s for (_g, s) in gmd})
        for stage in stages:
            for grp in [g for g in labels if g != ref]:
                rng = np.random.default_rng(SEED)
                gen = torch.Generator(); gen.manual_seed(SEED)
                Zr, Zg = gmd[(ref, stage)], gmd[(grp, stage)]
                pick = rng.choice(len(Zr), size=N_DRAWS, replace=False)
                pool_p, pool_c = trial_pool(species, stage, N_SESS * N_TRIALS, rng)
                pool_p = pool_p.reshape(N_SESS, N_TRIALS, P_MAX)
                pool_c = pool_c.reshape(N_SESS, N_TRIALS)
                names = ["ref", "full"] + [f"minus_{p}" for p in PARAMS] \
                        + [f"only_{p}" for p in PARAMS]
                acc = np.empty((N_DRAWS, len(names), len(STATS)))
                for di, dr in enumerate(pick):
                    zr, zg = Zr[dr].copy(), Zg[dr].copy()
                    Z = [zr, zg]
                    for j in range(len(PARAMS)):
                        z = zg.copy(); z[j] = zr[j]; Z.append(z)
                    for j in range(len(PARAMS)):
                        z = zr.copy(); z[j] = zg[j]; Z.append(z)
                    theta = to_constrained(np.array(Z), kinds)
                    acc[di] = simulate_configs(theta, pool_p, pool_c, sim_fn, gen)
                d_full = acc[:, 1, :] - acc[:, 0, :]
                for si, st in enumerate(STATS):
                    base = d_full[:, si]
                    lo, med, hi = np.percentile(base, [2.5, 50, 97.5])
                    rows.append(dict(species=species, stage=stage, group=grp,
                                     reference=ref, statistic=st, arm="full",
                                     param="", delta_median=med, delta_lo95=lo,
                                     delta_hi95=hi, contribution_median=np.nan,
                                     contribution_frac=np.nan,
                                     ref_level=float(np.median(acc[:, 0, si]))))
                    for j, p in enumerate(PARAMS):
                        dm = acc[:, 2 + j, si] - acc[:, 0, si]
                        contrib = base - dm
                        lo2, med2, hi2 = np.percentile(dm, [2.5, 50, 97.5])
                        rows.append(dict(
                            species=species, stage=stage, group=grp, reference=ref,
                            statistic=st, arm="minus", param=p,
                            delta_median=med2, delta_lo95=lo2, delta_hi95=hi2,
                            contribution_median=float(np.median(contrib)),
                            contribution_frac=(float(np.median(contrib) / med)
                                               if abs(med) > 1e-9 else np.nan),
                            ref_level=float(np.median(acc[:, 0, si]))))
                        do = acc[:, 2 + len(PARAMS) + j, si] - acc[:, 0, si]
                        lo3, med3, hi3 = np.percentile(do, [2.5, 50, 97.5])
                        rows.append(dict(
                            species=species, stage=stage, group=grp, reference=ref,
                            statistic=st, arm="only", param=p,
                            delta_median=med3, delta_lo95=lo3, delta_hi95=hi3,
                            contribution_median=float(np.median(do)),
                            contribution_frac=(float(np.median(do) / med)
                                               if abs(med) > 1e-9 else np.nan),
                            ref_level=float(np.median(acc[:, 0, si]))))
                print(f"  {species} {stage} {grp}: dAcc={np.median(d_full[:,0]):+.4f} "
                      f"dRT={np.median(d_full[:,1]):+.4f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUTDIR, "param_swap_decomposition.csv"),
                              index=False)
    print(f"wrote {OUTDIR}/param_swap_decomposition.csv")


if __name__ == "__main__":
    main()
