#!/usr/bin/env python
"""Prior-predictive behaviour check: v1 vs v2 prior vs real data (accuracy, RT, chance rate, timeouts).

Simulated accuracy is read from `prev_outcome_signed` at trial t+1.

Usage:
  .venv/bin/python scripts/prior_predictive_compare.py [--n 200] [--seed 7]
                        [--species human,marmoset] [--out prior_v2]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

torch.distributions.Distribution.set_default_validate_args(False)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "ALLspecies_trials_FINAL.csv.gz")

# species -> (v1 model name, v2 model name, SPECIES env value, real-unit granularity)
SPECIES_MODELS = {
    "human": ("lapse_noleak_ar_human", "lapse_noleak_ar_human_v2", "human", "subject"),
    "marmoset": ("lapse_noleak_ar", "lapse_noleak_ar_v2", "marmoset", "cell"),
}
MIN_REAL_TRIALS = 64   # marmoset cell inclusion rule


# ---- real behaviour ----
def real_stats(species: str) -> dict:
    want = "Human" if species == "human" else "Marmoset"
    d = pd.read_csv(
        DATA,
        usecols=["name", "specie", "stage", "choice", "correct_side", "rt"],
        dtype={"stage": str},
        low_memory=False,
    )
    d = d[(d.specie == want) & d.rt.notna() & d.choice.notna() & d.correct_side.notna()]
    d["corr"] = (d.choice == d.correct_side).astype(float)
    keys = ["name"] if species == "human" else ["name", "stage"]
    g = d.groupby(keys).agg(acc=("corr", "mean"), n=("corr", "size"), mrt=("rt", "mean"))
    g = g[g.n >= (1 if species == "human" else MIN_REAL_TRIALS)]
    return dict(
        n_units=int(len(g)),
        acc_p10=float(np.percentile(g.acc, 10)),
        acc_median=float(np.percentile(g.acc, 50)),
        acc_p90=float(np.percentile(g.acc, 90)),
        frac_chance=float((g.acc < 0.6).mean()),
        rt_mean=float(d.rt.mean()),
        rt_median=float(d.rt.median()),
        sess_mrt_p10=float(np.percentile(g.mrt, 10)),
        sess_mrt_median=float(np.percentile(g.mrt, 50)),
        sess_mrt_p90=float(np.percentile(g.mrt, 90)),
    )


# ---- simulated behaviour ----
def simulate_stats(model_name: str, n_sessions: int, seed: int) -> dict:
    """Run in a subprocess with SPECIES already set."""
    from sbi_for_diffusion_models.model_specs import select_model, simulation_overrides_for
    from sbi_for_diffusion_models.models.rt_choice_model import max_num_pulses
    from sbi_for_diffusion_models.data_simulator import (
        simulate_training_sessions_ar,
        trial_feature_dim,
    )
    from sbi_for_diffusion_models.run_config import RUN_CONFIG_PARAMS, T_MAX

    cfg = RUN_CONFIG_PARAMS
    sim_fn, prior, param_names, _tag, ar = select_model(model_name)
    if not ar:
        raise SystemExit(f"{model_name}: this check is written for AR models only")
    ov = simulation_overrides_for(model_name)
    T = int(ov.get("num_trials_per_session", cfg.NUM_TRIALS_OBS))
    P = max_num_pulses()

    theta, x = simulate_training_sessions_ar(
        prior,
        num_sessions=n_sessions,
        num_trials=T,
        simulate_batch_fn=sim_fn,
        device=torch.device("cpu"),
        mu_sensory=float(cfg.MU_SENSORY),
        p_success=cfg.P_SUCCESS_TRAIN_VALUES,
        P=P,
        log_rt=bool(cfg.LOG_RT_MANUALLY),
        seed=seed,
        warn_on_timeouts=False,
        pulse_generator_fn=ov.get("pulse_generator_fn"),
        p_success_per_trial_fn=ov.get("p_success_per_trial_fn"),
    )
    x3 = x.view(n_sessions, T, trial_feature_dim(P, ar=True)).numpy()
    rt = np.exp(x3[:, :, 0])
    outcome = x3[:, 1:, 3]                      # (N, T-1), +1 correct / -1 error
    correct = (outcome > 0).astype(float)
    hit = rt < float(T_MAX) - 1e-3

    acc = correct.mean(axis=1)
    sess_mrt = np.array([rt[i][hit[i]].mean() if hit[i].any() else np.nan for i in range(n_sessions)])
    pooled = rt[hit]
    th = theta.numpy()
    return dict(
        model=model_name, n_sessions=int(n_sessions), n_trials=int(T),
        acc_p10=float(np.percentile(acc, 10)),
        acc_median=float(np.percentile(acc, 50)),
        acc_p90=float(np.percentile(acc, 90)),
        acc_mean=float(acc.mean()),
        frac_chance=float((acc < 0.6).mean()),
        rt_mean=float(pooled.mean()), rt_median=float(np.median(pooled)),
        sess_mrt_p10=float(np.nanpercentile(sess_mrt, 10)),
        sess_mrt_median=float(np.nanpercentile(sess_mrt, 50)),
        sess_mrt_p90=float(np.nanpercentile(sess_mrt, 90)),
        timeout_rate=float((~hit).mean()),
        timeout_p90_per_session=float(np.percentile((~hit).mean(axis=1), 90)),
        theta_median={n: float(np.median(th[:, i])) for i, n in enumerate(param_names)},
    )


def verdict(sim: dict, real: dict) -> dict:
    """Gate criteria. `pass` requires all of them."""
    c = {}
    c["real_median_inside_sim_p10_p90"] = bool(
        sim["acc_p10"] <= real["acc_median"] <= sim["acc_p90"]
    )
    c["sim_median_inside_real_p10_p90"] = bool(
        real["acc_p10"] <= sim["acc_median"] <= real["acc_p90"]
    )
    c["chance_rate_ok"] = bool(sim["frac_chance"] <= real["frac_chance"] + 0.15)
    c["real_rt_median_inside_sim_sess_range"] = bool(
        sim["sess_mrt_p10"] <= real["rt_median"] <= sim["sess_mrt_p90"]
    )
    c["timeouts_ok"] = bool(sim["timeout_rate"] <= 0.05)
    c["pass"] = all(v for k, v in c.items())
    return c


def run_species(species: str, n: int, seed: int) -> dict:
    v1, v2, sp_env, gran = SPECIES_MODELS[species]
    real = real_stats(species)
    out = {"species": species, "granularity": gran, "real": real, "sims": {}}
    for tag, mn in (("v1_old", v1), ("v2_new", v2)):
        env = dict(os.environ, SPECIES=sp_env)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", mn, str(n), str(seed)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"worker failed for {mn}:\n{r.stdout}\n{r.stderr}")
        sim = json.loads(r.stdout.strip().splitlines()[-1])
        out["sims"][tag] = {**sim, "verdict": verdict(sim, real)}
    return out


def _fmt(d, keys):
    return "  ".join(f"{k}={d[k]:.3f}" for k in keys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=3, metavar=("MODEL", "N", "SEED"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--species", default="human,marmoset")
    ap.add_argument("--out", default=os.path.join(ROOT, "prior_v2"))
    a = ap.parse_args()

    if a.worker:
        mn, n, seed = a.worker[0], int(a.worker[1]), int(a.worker[2])
        print(json.dumps(simulate_stats(mn, n, seed)))
        return

    os.makedirs(a.out, exist_ok=True)
    results = []
    for sp in [s.strip() for s in a.species.split(",") if s.strip()]:
        res = run_species(sp, a.n, a.seed)
        results.append(res)
        real = res["real"]
        print(f"\n================ {sp.upper()} ================")
        print(f"REAL  (n={real['n_units']} {res['granularity']}s)   "
              + _fmt(real, ["acc_p10", "acc_median", "acc_p90", "frac_chance",
                            "rt_mean", "rt_median",
                            "sess_mrt_p10", "sess_mrt_median", "sess_mrt_p90"]))
        for tag, sim in res["sims"].items():
            print(f"\n{tag:8s} {sim['model']}  (N={sim['n_sessions']} x T={sim['n_trials']})")
            print("   acc     " + _fmt(sim, ["acc_p10", "acc_median", "acc_p90",
                                             "acc_mean", "frac_chance"]))
            print("   rt      " + _fmt(sim, ["rt_mean", "rt_median", "sess_mrt_p10",
                                             "sess_mrt_median", "sess_mrt_p90"]))
            print("   timeout " + _fmt(sim, ["timeout_rate", "timeout_p90_per_session"]))
            print("   theta median " + ", ".join(
                f"{k}={v:.3f}" for k, v in sim["theta_median"].items()))
            v = sim["verdict"]
            print("   GATE    " + "  ".join(
                f"{k}={'PASS' if val else 'FAIL'}" for k, val in v.items()))
    path = os.path.join(a.out, "prior_predictive_compare.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {path}")
    ok = all(r["sims"]["v2_new"]["verdict"]["pass"] for r in results)
    print(f"\nOVERALL v2 GATE: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
