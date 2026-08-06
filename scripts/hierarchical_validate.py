#!/usr/bin/env python
"""Validation step 1 of HIERARCHICAL_PLAN.md: stage-2-only simulation-based calibration.

Draws population parameters and synthetic observations from the model's OWN prior
predictive, using the real `S_tilde` and the real design (group / animal / stage /
covariate assignments) so the information geometry matches the actual data. Refits each
replicate and checks that the rank of each true value within its posterior is uniform.
Non-uniform ranks mean the stage-2 sampler or the identifiability constraints are wrong,
independently of anything to do with NPE.

Because "the ranks looked uniform" is only meaningful if the test could have failed, this
also runs a POWER CHECK: replicates simulated under one hyperprior and fitted under a
deliberately wrong one. Those ranks must come out non-uniform. A run where both the main
check and the power check pass is informative; one where both "pass" means the test is blind.

Handles BOTH species. Humans use `two_level_model`; marmosets use `three_level_model`, whose
tracked scalars additionally include `sigma_within`, `beta_stage`, `beta_gxs` (non-reference
groups only — the reference group's are identically zero by construction, so they have no
meaningful rank) and `beta_cov`.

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

SPECIES = os.environ.get("SPECIES", "human")
_DEFAULT_SOURCE = {"human": "group_outputs_humans", "marmoset": "group_outputs_sessions"}
SOURCE_DIR = os.environ.get("SOURCE_DIR", _DEFAULT_SOURCE.get(SPECIES, ""))
OUTDIR = os.environ.get("OUTDIR", "hierarchical/sbc")
N_SBC = int(os.environ.get("N_SBC", "128"))
N_POWER = int(os.environ.get("N_POWER", "48"))
SKIP_POWER = os.environ.get("SKIP_POWER", "0") in ("1", "true", "True")
NUM_WARMUP = int(os.environ.get("NUM_WARMUP", "400"))
NUM_SAMPLES = int(os.environ.get("NUM_SAMPLES", "1000"))
# Posterior draws are thinned to this many before ranking, so autocorrelation does not
# distort the rank distribution.
N_RANK_DRAWS = int(os.environ.get("N_RANK_DRAWS", "99"))
N_BINS = int(os.environ.get("N_BINS", "8"))
SEED = int(os.environ.get("SEED", "0"))
CORR = os.environ.get("CORR", "lkj")
POP_DIST = os.environ.get("POP_DIST", "normal")
ANIMAL_DIST = os.environ.get("ANIMAL_DIST", "normal")
TARGET_ACCEPT = float(os.environ.get("TARGET_ACCEPT", "0.8"))
# SBC fits one chain per replicate; parallelism across replicates is obtained by
# running several SBC processes with disjoint SEED ranges and merging.
NUM_CHAINS = int(os.environ.get("NUM_CHAINS", "1"))
# --- CPU parallelism -------------------------------------------------------------------
# `nproc` reports 1 here only because OMP_NUM_THREADS=1; the real allocation is NSLOTS (SGE)
# and CPU affinity is wider. JAX exposes one host device by default, so num_chains>1 with
# chain_method="sequential" serialises the chains onto a single core AND recompiles per
# chain. Forcing one host device per chain and using chain_method="parallel" measured 47.1s
# -> 2.1s on the human two-level model (4 chains x 400 iters). Must be set BEFORE jax is
# imported, hence at module scope.
CHAIN_METHOD = os.environ.get("CHAIN_METHOD", "parallel")
_slots = int(os.environ.get("NSLOTS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
HOST_DEVICES = int(os.environ.get("HOST_DEVICES", max(1, min(_slots, NUM_CHAINS))))
if CHAIN_METHOD == "parallel" and HOST_DEVICES > 1:
    _xla = os.environ.get("XLA_FLAGS", "")
    if "xla_force_host_platform_device_count" not in _xla:
        os.environ["XLA_FLAGS"] = (
            f"{_xla} --xla_force_host_platform_device_count={HOST_DEVICES}").strip()

# The power check fits with a between-unit scale prior this many times too small.
POWER_SIGMA_FRAC = float(os.environ.get(
    "POWER_SIGMA_FRAC", os.environ.get("POWER_TAU_FRAC", "0.05")))
# Reduced SBC design for the three-level model: keep this many animals per group (0 = all)
# and at most this many sessions per animal (0 = all). SBC cost scales with the design, and
# stage-2 SBC is a test of the SAMPLER and the IDENTIFIABILITY CONSTRAINTS — both of which a
# reduced design exercises. Whatever is used is recorded in the verdict JSON, never implicit.
SBC_ANIMALS_PER_GROUP = int(os.environ.get("SBC_ANIMALS_PER_GROUP", "0"))
SBC_MAX_SESSIONS_PER_ANIMAL = int(os.environ.get("SBC_MAX_SESSIONS_PER_ANIMAL", "0"))


# ------------------------------------------------------------------ tracked scalars


class Tracker:
    """Which population scalars get a rank, and how to flatten them consistently.

    A site is tracked as `(name, [labels_per_leading_axis...], take_or_None)`. `take`
    selects a subset along the FIRST axis; it exists for `beta_gxs`, whose reference-group
    rows are identically zero by construction. Those carry no information, their rank is
    degenerate, and including them would fabricate a pile of "rejections" that say nothing
    about calibration.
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


def uniformity(ranks: np.ndarray, n_rank_draws: int, n_bins: int) -> dict:
    """Chi-square GOF of ranks against discrete uniform on {0..n_rank_draws}."""
    edges = np.linspace(-0.5, n_rank_draws + 0.5, n_bins + 1)
    obs, _ = np.histogram(ranks, bins=edges)
    exp = np.full(n_bins, len(ranks) / n_bins)
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(stats.chi2.sf(chi2, df=n_bins - 1))
    # Also a KS test against the continuous uniform, which is more sensitive to drift.
    ks = stats.kstest((ranks + 0.5) / (n_rank_draws + 1), "uniform")
    return dict(chi2=chi2, chi2_p=p, ks_stat=float(ks.statistic),
                ks_p=float(ks.pvalue), mean_rank=float(ranks.mean()),
                expected_mean_rank=n_rank_draws / 2.0)


def report(df: pd.DataFrame, label: str, alpha: float = 0.05) -> dict:
    n = len(df)
    n_bad_chi2 = int((df.chi2_p < alpha).sum())
    n_bad_ks = int((df.ks_p < alpha).sum())
    # With n independent tests at alpha, expect alpha*n false positives by chance.
    expected = alpha * n
    print(f"\n  [{label}] {n} scalars, alpha={alpha}")
    print(f"    chi-square rejections: {n_bad_chi2}/{n} (chance expectation {expected:.1f})")
    print(f"    KS rejections:         {n_bad_ks}/{n} (chance expectation {expected:.1f})")
    print(f"    min chi2 p={df.chi2_p.min():.4g}   min KS p={df.ks_p.min():.4g}")
    worst = df.nsmallest(6, "chi2_p")[["scalar", "chi2_p", "ks_p", "mean_rank"]]
    print(f"    least uniform scalars:\n{worst.to_string(index=False)}")
    by_site = df.assign(rej=df.chi2_p < alpha).groupby("site").rej.agg(["sum", "count"])
    print(f"    rejections by site:\n{by_site.to_string()}")
    return dict(n_scalars=n, n_reject_chi2=n_bad_chi2, n_reject_ks=n_bad_ks,
                expected_by_chance=expected,
                min_chi2_p=float(df.chi2_p.min()), min_ks_p=float(df.ks_p.min()),
                by_site={str(k): int(v) for k, v in by_site["sum"].items()})


def plot_ranks(ranks, names, outpath, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sites: dict[str, list[int]] = {}
    for j, nm in enumerate(names):
        sites.setdefault(nm.split("[")[0], []).append(j)

    n = len(sites)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.3), squeeze=False)
    for ax, (site, idx) in zip(axes[0], sites.items()):
        pooled = ranks[:, idx].reshape(-1)
        ax.hist(pooled, bins=N_BINS, range=(-0.5, N_RANK_DRAWS + 0.5),
                color="steelblue", alpha=0.75)
        exp = len(pooled) / N_BINS
        ax.axhline(exp, color="black", ls="--", lw=1, label="uniform")
        # Binomial 95% band for the count in each bin.
        sd = np.sqrt(len(pooled) * (1 / N_BINS) * (1 - 1 / N_BINS))
        ax.axhspan(exp - 1.96 * sd, exp + 1.96 * sd, color="grey", alpha=0.22,
                   label="95% band")
        ax.set_title(f"{site}  ({len(idx)} scalars)", fontsize=10)
        ax.set_xlabel("rank of truth")
        ax.legend(fontsize=6.5)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------- the SBC loop


def run_sbc(label, n_rep, model, args_no_obs, fit_kwargs, sim_kwargs, tracker, base_seed):
    import jax
    from numpyro.infer import MCMC, NUTS, Predictive

    names = tracker.names

    # Simulate from the model's own prior predictive: no separate simulator to disagree with.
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
    """Reduce the three-level design for SBC, keeping its structure intact.

    Preserves the group structure and every stage; what it changes is scale. A no-op unless
    the SBC_* environment variables are set.
    """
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

    spec = H.spec_for(SPECIES)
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

    # A pass is only meaningful if the test has power, so break the model on purpose.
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
