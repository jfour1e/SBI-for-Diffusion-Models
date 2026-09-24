#!/usr/bin/env python
"""Stage-2-only simulation-based calibration (SBC) of the hierarchical model.

Simulates from the model's prior predictive on the real design, refits each replicate and
ranks the true population scalars. Also runs a power check: simulate under one hyperprior,
fit under a misspecified one. Humans use `two_level_model`, marmosets `three_level_model`.

Usage
-----
    python scripts/hierarchical_validate.py
    SPECIES=marmoset OUTDIR=hierarchical/sbc_marmoset N_SBC=96 N_POWER=32 \
        PYTHONUNBUFFERED=1 python scripts/hierarchical_validate.py
    SKIP_POWER=1 python scripts/hierarchical_validate.py
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

from sbi_for_diffusion_models.sbc_stats import plot_ranks as _plot_ranks
from sbi_for_diffusion_models.sbc_stats import report, uniformity

SPECIES = os.environ.get("SPECIES", "human")
_DEFAULT_SOURCE = {"human": "group_outputs_humans", "marmoset": "group_outputs_sessions"}
SOURCE_DIR = os.environ.get("SOURCE_DIR", _DEFAULT_SOURCE.get(SPECIES, ""))
OUTDIR = os.environ.get("OUTDIR", "hierarchical/sbc")
N_SBC = int(os.environ.get("N_SBC", "128"))
N_POWER = int(os.environ.get("N_POWER", "48"))
SKIP_POWER = os.environ.get("SKIP_POWER", "0") in ("1", "true", "True")
NUM_WARMUP = int(os.environ.get("NUM_WARMUP", "400"))
NUM_SAMPLES = int(os.environ.get("NUM_SAMPLES", "1000"))
# posterior draws are thinned to this many before ranking
N_RANK_DRAWS = int(os.environ.get("N_RANK_DRAWS", "99"))
N_BINS = int(os.environ.get("N_BINS", "8"))
SEED = int(os.environ.get("SEED", "0"))
CORR = os.environ.get("CORR", "lkj")
POP_DIST = os.environ.get("POP_DIST", "normal")
ANIMAL_DIST = os.environ.get("ANIMAL_DIST", "normal")
TARGET_ACCEPT = float(os.environ.get("TARGET_ACCEPT", "0.8"))
NUM_CHAINS = int(os.environ.get("NUM_CHAINS", "1"))
# XLA_FLAGS must be set before jax is imported
CHAIN_METHOD = os.environ.get("CHAIN_METHOD", "parallel")
_slots = int(os.environ.get("NSLOTS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
HOST_DEVICES = int(os.environ.get("HOST_DEVICES", max(1, min(_slots, NUM_CHAINS))))
if CHAIN_METHOD == "parallel" and HOST_DEVICES > 1:
    _xla = os.environ.get("XLA_FLAGS", "")
    if "xla_force_host_platform_device_count" not in _xla:
        os.environ["XLA_FLAGS"] = (
            f"{_xla} --xla_force_host_platform_device_count={HOST_DEVICES}").strip()

# power check fits with the between-unit scale prior scaled by this fraction
POWER_SIGMA_FRAC = float(os.environ.get(
    "POWER_SIGMA_FRAC", os.environ.get("POWER_TAU_FRAC", "0.05")))
# optional reduced three-level design: animals per group / sessions per animal (0 = all)
SBC_ANIMALS_PER_GROUP = int(os.environ.get("SBC_ANIMALS_PER_GROUP", "0"))
SBC_MAX_SESSIONS_PER_ANIMAL = int(os.environ.get("SBC_MAX_SESSIONS_PER_ANIMAL", "0"))


# ------------------------------------------------------------------ tracked scalars


class Tracker:
    """Population scalars to rank, flattened consistently.

    Each site is `(name, [labels_per_leading_axis...], take_or_None)`; `take` selects a
    subset along the first axis (used to drop the reference group from `beta_gxs`).
    """

    def __init__(self, sites):
        self.sites = sites
        self.names = []
        for site, axis_labels, take in sites:
            labs = [list(a) for a in axis_labels]
            if take is not None:
                labs[0] = [labs[0][i] for i in take]
            idx = [()]
            for lab in labs:
                idx = [t + (str(l),) for t in idx for l in lab]
            self.names += [f"{site}[{','.join(t)}]" for t in idx]

    @staticmethod
    def _slice(arr, take):
        return arr if take is None else arr[:, np.asarray(take)]

    def truth_vector(self, truth, i):
        out = []
        for site, _labs, take in self.sites:
            arr = np.asarray(truth[site])[i][None, ...]     # (1, ...)
            out.append(self._slice(arr, take).reshape(-1))
        return np.concatenate(out)

    def posterior_matrix(self, post, n_rank_draws):
        cols = []
        for site, _labs, take in self.sites:
            arr = np.asarray(post[site])                    # (n_draws, ...)
            keep = np.linspace(0, arr.shape[0] - 1, n_rank_draws).astype(int)
            cols.append(self._slice(arr[keep], take).reshape(n_rank_draws, -1))
        return np.concatenate(cols, axis=1)


def build_tracker(spec, design_or_labels, prior):
    """Tracked population scalars for the species' model."""
    P = list(prior.param_names)
    if not spec.has_subject_level:
        labels = design_or_labels
        return Tracker([
            ("mu_group", [labels, P], None),
            ("sigma_between", [labels, P], None),
        ])
    d = design_or_labels
    ref_i = d.reference_index(spec.reference_group)
    nonref = [g for g in range(d.n_groups) if g != ref_i]
    sites = [
        ("mu_group", [d.group_labels, P], None),
        ("sigma_between", [d.group_labels, P], None),
        ("sigma_within", [d.group_labels, P], None),
        ("beta_stage", [d.stage_labels, P], None),
        ("beta_gxs", [d.group_labels, d.stage_labels, P], nonref),
    ]
    if d.X is not None:
        sites.append(("beta_cov", [d.covariate_names, P], None))
    return Tracker(sites)


# ------------------------------------------------------------------------- statistics


def plot_ranks(ranks, names, outpath, title):
    _plot_ranks(ranks, names, outpath, title,
                n_rank_draws=N_RANK_DRAWS, n_bins=N_BINS)


# ------------------------------------------------------------------------- the SBC loop


def run_sbc(label, n_rep, model, args_no_obs, fit_kwargs, sim_kwargs, tracker, base_seed):
    import jax
    from numpyro.infer import MCMC, NUTS, Predictive

    names = tracker.names

    # simulate from the model's prior predictive
    pred = Predictive(model, num_samples=n_rep)
    truth = pred(jax.random.PRNGKey(base_seed), None, *args_no_obs, **sim_kwargs)
    obs_all = np.asarray(truth["obs"])          # (n_rep, N, D)
    print(f"  [{label}] simulated {obs_all.shape} from the prior predictive, "
          f"{len(names)} tracked scalars", flush=True)

    ranks = np.zeros((n_rep, len(names)), dtype=int)
    t0 = time.time()
    for i in range(n_rep):
        mcmc = MCMC(
            NUTS(model, target_accept_prob=TARGET_ACCEPT),
            num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES, num_chains=1,
            progress_bar=False,
        )
        mcmc.run(jax.random.PRNGKey(base_seed + 10_000 + i), obs_all[i], *args_no_obs,
                 **fit_kwargs)
        post = mcmc.get_samples()
        draws = tracker.posterior_matrix(post, N_RANK_DRAWS)
        true_vec = tracker.truth_vector(truth, i)
        ranks[i] = (draws < true_vec[None, :]).sum(axis=0)
        if (i + 1) % 4 == 0 or i == n_rep - 1:
            el = time.time() - t0
            print(f"  [{label}] {i + 1}/{n_rep} replicates  "
                  f"({el / (i + 1):.1f}s each, {el / 60:.1f} min elapsed, "
                  f"~{(n_rep - i - 1) * el / (i + 1) / 60:.0f} min left)", flush=True)

    rows = []
    for j, nm in enumerate(names):
        r = uniformity(ranks[:, j], N_RANK_DRAWS, N_BINS)
        rows.append(dict(label=label, scalar=nm, site=nm.split("[")[0], **r))
    return pd.DataFrame(rows), ranks, names


def subsample_units(units, rng):
    """Subsample animals/sessions per the SBC_* env vars (no-op if unset)."""
    if SBC_ANIMALS_PER_GROUP <= 0 and SBC_MAX_SESSIONS_PER_ANIMAL <= 0:
        return units
    by_group: dict[str, set[str]] = {}
    for u in units:
        by_group.setdefault(str(u.meta["group"]), set()).add(str(u.meta["animal"]))
    keep_animals: set[str] = set()
    for _g, animals in sorted(by_group.items()):
        uniq = sorted(animals)
        if 0 < SBC_ANIMALS_PER_GROUP < len(uniq):
            uniq = list(rng.choice(uniq, SBC_ANIMALS_PER_GROUP, replace=False))
        keep_animals |= set(uniq)
    out = [u for u in units if str(u.meta["animal"]) in keep_animals]
    if SBC_MAX_SESSIONS_PER_ANIMAL > 0:
        kept, seen = [], {}
        for u in out:
            a = str(u.meta["animal"])
            seen[a] = seen.get(a, 0) + 1
            if seen[a] <= SBC_MAX_SESSIONS_PER_ANIMAL:
                kept.append(u)
        out = kept
    return out


def main() -> None:
    import sbi_for_diffusion_models.hierarchical as H

    spec = H.spec_for(SPECIES, SOURCE_DIR)
    os.makedirs(OUTDIR, exist_ok=True)
    prior = spec.prior()
    rng = np.random.default_rng(SEED)

    if spec.has_subject_level:
        units = H.load_marmoset_session_units(SOURCE_DIR, spec)
        n_full = len(units)
        units = subsample_units(units, rng)
        design = H.units_to_design(units, spec)
        model = H.three_level_model
        ref_i = design.reference_index(spec.reference_group)
        args_no_obs = (
            design.S_obs, design.animal_idx, design.animal_group_idx, design.stage_idx,
            design.X, design.n_groups, design.n_animals, design.n_stages,
            prior.loc_arr, prior.scale_arr,
        )
        base_kwargs = dict(reference_group=ref_i, corr=CORR, pop_dist=POP_DIST,
                           animal_dist=ANIMAL_DIST)
        tracker = build_tracker(spec, design, prior)
        design_info = dict(
            n_sessions=design.n_sessions, n_animals=design.n_animals,
            n_stages=design.n_stages, n_groups=design.n_groups,
            full_n_sessions=n_full,
            animals_per_group=SBC_ANIMALS_PER_GROUP or None,
            max_sessions_per_animal=SBC_MAX_SESSIONS_PER_ANIMAL or None,
        )
        print(f"=== stage-2 SBC: {spec.name} (three-level) ===")
        print(f"  {design.n_sessions} sessions (of {n_full}), {design.n_animals} animals, "
              f"{design.n_stages} stages, pop_dist={POP_DIST}, animal_dist={ANIMAL_DIST}")
    else:
        units = H.load_human_units(SOURCE_DIR, spec)
        _m, S_obs, group_idx, labels = H.units_to_arrays(units, spec)
        model = H.two_level_model
        args_no_obs = (S_obs, group_idx, len(labels), prior.loc_arr, prior.scale_arr)
        base_kwargs = dict(corr=CORR, pop_dist=POP_DIST)
        tracker = build_tracker(spec, labels, prior)
        design_info = dict(n_units=len(units), groups=H.group_counts(units))
        print(f"=== stage-2 SBC: {spec.name} (two-level) ===")
        print(f"  {len(units)} units, groups={H.group_counts(units)}, pop_dist={POP_DIST}")

    print(f"  {N_SBC} replicates x ({NUM_WARMUP} warmup + {NUM_SAMPLES} samples), "
          f"ranks from {N_RANK_DRAWS} thinned draws, {N_BINS} bins", flush=True)

    df_main, ranks_main, names = run_sbc(
        "main", N_SBC, model, args_no_obs, base_kwargs, base_kwargs, tracker, SEED)
    df_main.to_csv(os.path.join(OUTDIR, "sbc_main.csv"), index=False)
    np.save(os.path.join(OUTDIR, "sbc_ranks_main.npy"), ranks_main)
    with open(os.path.join(OUTDIR, "sbc_scalars.json"), "w") as f:
        json.dump(names, f, indent=1)
    summ_main = report(df_main, "main")
    plot_ranks(ranks_main, names, os.path.join(OUTDIR, "sbc_ranks_main.png"),
               f"Stage-2 SBC, {spec.name}: {N_SBC} replicates (should be flat)")

    # power check: fit a misspecified model
    summ_power = None
    if not SKIP_POWER:
        print(f"\n  power check: simulate with sigma_median_frac=0.5, "
              f"fit with {POWER_SIGMA_FRAC} ({0.5 / POWER_SIGMA_FRAC:.0f}x too small)",
              flush=True)
        df_power, ranks_power, _ = run_sbc(
            "power", N_POWER, model, args_no_obs,
            dict(base_kwargs, sigma_median_frac=POWER_SIGMA_FRAC), base_kwargs,
            tracker, SEED + 999)
        df_power.to_csv(os.path.join(OUTDIR, "sbc_power.csv"), index=False)
        summ_power = report(df_power, "power")
        plot_ranks(ranks_power, names, os.path.join(OUTDIR, "sbc_ranks_power.png"),
                   f"Power check (misspecified fit): {N_POWER} replicates "
                   f"(should be NON-flat)")

    main_ok = summ_main["n_reject_chi2"] <= max(3, 2 * summ_main["expected_by_chance"])
    power_ok = summ_power is None or (
        summ_power["n_reject_chi2"] > 2 * summ_power["expected_by_chance"]
    )
    verdict = (
        "PASS" if (main_ok and power_ok) else
        "FAIL (calibration)" if not main_ok else
        "INCONCLUSIVE (test lacks power — a pass would be meaningless)"
    )
    print(f"\n=== VERDICT: {verdict} ===")
    if summ_power is not None:
        print(f"  main rejections {summ_main['n_reject_chi2']}/{summ_main['n_scalars']} "
              f"(want <= ~{2 * summ_main['expected_by_chance']:.0f}), "
              f"power-check rejections {summ_power['n_reject_chi2']}/"
              f"{summ_power['n_scalars']} (want many)")

    with open(os.path.join(OUTDIR, "sbc_verdict.json"), "w") as f:
        json.dump(dict(species=spec.name, verdict=verdict, main=summ_main,
                       power=summ_power, n_sbc=N_SBC, n_power=N_POWER,
                       num_warmup=NUM_WARMUP, num_samples=NUM_SAMPLES,
                       n_rank_draws=N_RANK_DRAWS, n_bins=N_BINS,
                       power_sigma_frac=POWER_SIGMA_FRAC, corr=CORR,
                       pop_dist=POP_DIST, animal_dist=ANIMAL_DIST,
                       design=design_info), f, indent=2)
    print(f"\nWrote SBC outputs to {OUTDIR}")


if __name__ == "__main__":
    main()
