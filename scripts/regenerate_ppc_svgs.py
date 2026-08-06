#!/usr/bin/env python
"""Regenerate the best-fitting posterior-predictive checks as SVG (vector) for
sending to collaborators. Reuses each species' own PPC helpers and simulates
from the SAVED posteriors (no NPE reload, no GPU).

Each subject is scored by a PPC fit-quality metric: the mean standardized gap
between the observed accuracy / P(right) / timeout-rate and the posterior-
predictive distribution of each (lower = better fit). The best few per group
are re-plotted as SVG into ppc_svgs/<species>/.

Run one species per process (correct MODEL_NAME per species):
  MODEL_NAME=lapse_noleak_ar_human python scripts/regenerate_ppc_svgs.py humans
  MODEL_NAME=lapse_noleak_ar_mouse python scripts/regenerate_ppc_svgs.py mice
  MODEL_NAME=lapse_noleak_ar       python scripts/regenerate_ppc_svgs.py marmosets
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import torch

torch.manual_seed(0)
np.random.seed(0)

# Cheap scoring pass then full-resolution re-plot of only the selected subjects.
SCORE_NPPC = int(os.environ.get("SCORE_NPPC", "40"))


def fit_score(real, sim):
    """Mean standardized |observed - predicted| across acc / P(right) / timeout."""
    hit = real["hit"]
    if not hit.any():
        return np.inf
    obs = [((real["choice"][hit] == real["correct_side"][hit]).mean(), "acc_per_draw"),
           (real["choice"][hit].mean(), "p_right_per_draw"),
           (1.0 - hit.mean(), "timeout_per_draw")]
    zs = []
    for val, key in obs:
        s = np.asarray(sim[key], float)
        s = s[np.isfinite(s)]
        if s.size < 2:
            continue
        sd = s.std() or 1e-6
        zs.append(abs(val - s.mean()) / sd)
    return float(np.mean(zs)) if zs else np.inf


def _pick(rows, groups, n_per_group):
    sel = []
    for g in groups:
        gg = sorted([r for r in rows if r["group"] == g], key=lambda z: z["score"])
        sel += gg[:n_per_group]
    return sel


def run_humans(n_per_group=2):
    import fit_all_humans as M
    P = M.max_num_pulses()
    df = pd.read_csv("group_outputs_humans/all_subjects_FILTERED.csv")
    outdir = "ppc_svgs/humans"; os.makedirs(outdir, exist_ok=True)
    trial_dim = M.trial_feature_dim(P, ar=M.AUTOREGRESSIVE)
    rows = []
    n = len(df)
    for i, (_, r) in enumerate(df.iterrows()):
        subj, grp = r["subject"], r["group"]
        ppath = f"group_outputs_humans/subjects/{subj}/posterior.npy"
        if not os.path.exists(ppath):
            continue
        try:
            sessions, _ = M.load_human_sessions(csv_path=M.DATA_PATH, subject=subj,
                autoregressive=M.AUTOREGRESSIVE, test_only=True, drop_omissions=True)
            if not sessions:
                continue
            x = sessions[0]; T = x.shape[1] // trial_dim
            real = M._extract_real(x.cpu(), P)
            samples = np.load(ppath)
            sim = M.simulate_from_posterior_human(samples, SCORE_NPPC, T=T, P=P, device="cpu")
            rows.append(dict(subject=subj, group=grp, T=T, score=fit_score(real, sim),
                             real=real, samples=samples))
        except Exception as e:
            print(f"  [skip] {subj}: {e}")
        if (i + 1) % 20 == 0:
            print(f"  scored {i + 1}/{n}", flush=True)
    sel = _pick(rows, ["TD", "ASD", "PMS"], n_per_group)
    print(f"  selected {len(sel)}; re-plotting at N_PPC={M.N_PPC}", flush=True)
    for x in sel:
        out = f"{outdir}/ppc_{x['group']}_{x['subject']}.svg"
        sim = M.simulate_from_posterior_human(x["samples"], M.N_PPC, T=x["T"], P=P, device="cpu")
        M.plot_ppc(x["real"], sim,
                   label=f"{x['subject']} ({x['group']}, {x['T']} tr, fit z={x['score']:.2f})",
                   outpath=out, n_ppc=M.N_PPC)
        print(f"  wrote {out}  (z={x['score']:.2f})", flush=True)
    return sel


def _run_animals(M, outroot, outsubdir, groups, n_per_group, stage=None):
    from sbi_for_diffusion_models.model_specs import select_model
    sim_fn = select_model(M.MODEL_NAME)[0]
    P = M.max_num_pulses()
    trial_dim = M.trial_feature_dim(P, ar=M.AUTOREGRESSIVE)
    stage = stage or M.PPC_STAGES[0]
    means = [f for f in os.listdir(outroot) if f.startswith("all_") and f.endswith("_FILTERED.csv")][0]
    df = pd.read_csv(os.path.join(outroot, means))
    df = df[df["stage"] == stage]
    p_succ = M.STAGE_CAT_P_SUCCESS.get(stage, float(M.cfg.P_SUCCESS)) if hasattr(M, "STAGE_CAT_P_SUCCESS") \
        else M.STAGE_P_SUCCESS.get(stage, float(M.cfg.P_SUCCESS))
    outdir = f"ppc_svgs/{outsubdir}"; os.makedirs(outdir, exist_ok=True)
    load_fn = M.load_mouse_sessions if hasattr(M, "load_mouse_sessions") else M.load_marmoset_sessions
    is_mouse = hasattr(M, "load_mouse_sessions")

    def _simulate(samples, n_ppc):
        return M.simulate_from_posterior(samples, n_ppc, T=int(M.cfg.NUM_TRIALS_OBS),
            P=P, p_success=p_succ, simulate_batch_fn=sim_fn, autoregressive=M.AUTOREGRESSIVE,
            device="cpu")

    rows = []
    n = len(df)
    for i, (_, r) in enumerate(df.iterrows()):
        animal, grp = r["animal"], r["group"]
        ppath = os.path.join(outroot, "animals", str(animal), stage, "posterior_combined.npy")
        if not os.path.exists(ppath):
            continue
        try:
            sessions, _ = load_fn(csv_path=M.DATA_PATH, animal=animal, stage=stage,
                log_rt=bool(M.cfg.LOG_RT_MANUALLY), seed=M.SEED, autoregressive=M.AUTOREGRESSIVE)
            if not sessions:
                continue
            all_trials = torch.cat([x.reshape(-1, trial_dim) for x in sessions], dim=0)
            T = all_trials.shape[0]
            real = M._extract_real(all_trials.reshape(1, -1).cpu(), P, autoregressive=M.AUTOREGRESSIVE)
            samples = np.load(ppath)
            sim = _simulate(samples, SCORE_NPPC)
            rows.append(dict(animal=animal, group=grp, T=T, score=fit_score(real, sim),
                             real=real, samples=samples))
        except Exception as e:
            print(f"  [skip] {animal}: {e}")
        if (i + 1) % 20 == 0:
            print(f"  scored {i + 1}/{n}", flush=True)
    sel = _pick(rows, groups, n_per_group)
    print(f"  selected {len(sel)}; re-plotting at N_PPC={M.N_PPC}", flush=True)
    for x in sel:
        out = f"{outdir}/ppc_{x['group']}_{x['animal']}.svg"
        kw = dict(autoregressive=M.AUTOREGRESSIVE) if is_mouse else {}
        sim = _simulate(x["samples"], M.N_PPC)
        M.plot_ppc(x["real"], sim,
                   label=f"{x['animal']} ({x['group']}, {stage}, {x['T']} tr, fit z={x['score']:.2f})",
                   outpath=out, n_ppc=M.N_PPC, **kw)
        print(f"  wrote {out}  (z={x['score']:.2f})", flush=True)
    return sel


def run_mice(n_per_group=2):
    import fit_all_mice as M
    return _run_animals(M, "group_outputs_mice", "mice",
                        ["WT", "SHANK3-HET", "SHANK3-HOM"], n_per_group)


def run_marmosets(n_per_group=3):
    import fit_all_marmosets_all_stages as M
    return _run_animals(M, "group_outputs_ar_120k", "marmosets",
                        ["WT", "Shank3"], n_per_group)


DISPATCH = {"humans": run_humans, "mice": run_mice, "marmosets": run_marmosets}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in DISPATCH:
        sys.exit(f"usage: {sys.argv[0]} {{{'|'.join(DISPATCH)}}}")
    DISPATCH[sys.argv[1]]()
    print("done.")
