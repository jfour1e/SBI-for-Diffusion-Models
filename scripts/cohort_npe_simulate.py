#!/usr/bin/env python
"""Simulate one chunk of whole cohorts for the single-network hierarchical NPE.

Env vars:
  MODEL_NAME    unit-level model (default lapse_noleak_ar_human_v2)
  DESIGN_CSV    stage-1 all_subjects.csv giving subject, group, n_trials
  GROUPS        comma-separated modeled groups (default ASD,TD,PMS)
  T_SIM         trials simulated per unit (default 256)
  DESIGN        fixed | random | animal (default fixed). fixed reproduces DESIGN_CSV's cohort in
                every cohort; random draws each cohort's group sizes from N_RANGES and trial counts
                from TRIALS, so one network serves any cohort inside those ranges; animal is the
                three-level design (sessions in animals in groups) read from the real animal data
  animal:       DATA_PATH (trial csv with stage_cat, default mouse_cohort_62.csv), COHORT_CSV
                (roster, default DATA_PATH), STAGE (default 80-20; sets p_success), MAX_SESSIONS
                per animal (default 8, 0 = all), DESIGN_SEED (session subset, default 0),
                GROUPS default WT,SHANK3-HET,SHANK3-HOM, T_SIM default 384; requires SPECIES=mouse
  animal, SPECIES=marmoset: one design per stage in STAGES (colon-separated, default
                70-30:60-40:randomProb) from DATA_PATH (default ALLspecies_trials_FINAL.csv.gz);
                chunk c uses stage (c-1) mod len(STAGES) for all its cohorts (KIND=local: STAGE),
                stored per cohort as `condition`. MIN_TRIALS (default 1), EXCLUDE
                (colon-separated, default Nathanial), MAX_SESSIONS default 0, GROUPS default WT,Shank3,
                T_SIM default 512
  N_RANGES      random: one "lo-hi" per group in GROUPS order, e.g. "60-300,30-150,5-40"
  TRIALS        random: "pool" (resample DESIGN_CSV n_trials capped at T_SIM; default) or "lo-hi"
  T_BUCKET      units are simulated in buckets of their trial count rounded up to a multiple
                of this (default 64; 0 = every unit runs the full T_SIM)
  N_COHORTS     cohorts per chunk (default 64)
  KIND          train | val | local (default train)
  PHI_FILE      npz with `phi` (L, d_phi); required for KIND=local, whose chunk c simulates
                rows (c-1)*N_COHORTS .. c*N_COHORTS-1 instead of drawing phi from the hyperprior
  CHUNK_INDEX   default $SGE_TASK_ID, then 1
  SEED          base seed (default 0); chunk seed = SEED + 100000*KIND_INDEX + CHUNK_INDEX,
                KIND_INDEX = 0 train, 1 val, 2 local; also seeds the global torch RNG, which
                the accumulator's diffusion noise uses
  OUT_ROOT      default cohort_corpus
  HYPERPRIOR    preset name in HYPERPRIOR_PRESETS (default default)
  X_STORAGE     fp16 (one `x` array) | split (`x_rt` float16 + `x_int` int8) | packed
                (`x_rt` float16 + `x_cat` int8 + 2-bit `x_pulse`); split and packed are lossless
  COMPRESS      1 = write the chunk with np.savez_compressed (default 1)
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

torch.distributions.Distribution.set_default_validate_args(False)

from sbi_for_diffusion_models.cohort_npe import (
    HYPERPRIOR_PRESETS, AnimalDesignSet, CohortHyperprior, DesignSampler, animal_design_from_data,
    design_from_fit_csv, pack_x, simulate_animal_cohorts, simulate_cohorts, trials_pool_from_fit_csv,
)
from sbi_for_diffusion_models.load_mouse import STAGE_CAT_P_SUCCESS
from sbi_for_diffusion_models.models.rt_choice_model import max_num_pulses, sample_p_correct_marmoset_cascade
from sbi_for_diffusion_models.run_config import SPECIES

MARMOSET_STAGE_TASK = {"70-30": (0.7, None), "60-40": (0.6, None),
                       "randomProb": (None, sample_p_correct_marmoset_cascade)}


def _range(s: str) -> tuple[int, int]:
    lo, hi = s.split("-")
    return int(lo), int(hi)


def main() -> None:
    model_name = os.environ.get("MODEL_NAME", "lapse_noleak_ar_human_v2")
    design_csv = os.environ.get("DESIGN_CSV", "group_outputs_humans_geode171/all_subjects.csv")
    design_kind = os.environ.get("DESIGN", "fixed")
    animal = design_kind == "animal"
    marmoset = animal and SPECIES == "marmoset"
    default_groups = "WT,Shank3" if marmoset else "WT,SHANK3-HET,SHANK3-HOM" if animal else "ASD,TD,PMS"
    groups = tuple(os.environ.get("GROUPS", default_groups).split(","))
    t_sim = int(os.environ.get("T_SIM", "512" if marmoset else "384" if animal else "256"))
    t_bucket = int(os.environ.get("T_BUCKET", "64")) or None
    n_cohorts = int(os.environ.get("N_COHORTS", "64"))
    kind = os.environ.get("KIND", "train")
    task = os.environ.get("SGE_TASK_ID", "undefined")
    chunk = int(os.environ.get("CHUNK_INDEX", task if task != "undefined" else "1"))
    kind_index = {"train": 0, "val": 1, "local": 2}[kind]
    seed = int(os.environ.get("SEED", "0")) + 100000 * kind_index + chunk
    torch.manual_seed(seed)
    out_dir = os.path.join(os.environ.get("OUT_ROOT", "cohort_corpus"), model_name)
    os.makedirs(out_dir, exist_ok=True)

    overrides = HYPERPRIOR_PRESETS[os.environ.get("HYPERPRIOR", "default")]
    hp = CohortHyperprior.for_model(model_name, groups, overrides=overrides, session_level=animal)
    storage = os.environ.get("X_STORAGE", "fp16")
    if storage not in ("fp16", "split", "packed"):
        raise SystemExit(f"unknown X_STORAGE {storage!r}")

    meta = {"model_name": model_name, "design_csv": design_csv}
    rng = np.random.default_rng(seed)
    task = {}
    if marmoset:
        data_path = os.environ.get("DATA_PATH", "ALLspecies_trials_FINAL.csv.gz")
        stages = tuple(os.environ.get("STAGES", "70-30:60-40:randomProb").split(":"))
        min_trials = int(os.environ.get("MIN_TRIALS", "1"))
        exclude = tuple(e for e in os.environ.get("EXCLUDE", "Nathanial").split(":") if e)
        max_sessions = int(os.environ.get("MAX_SESSIONS", "0"))
        per_stage = {}
        for st in stages:
            d = animal_design_from_data(data_path, data_path, stage=st, groups=groups, t_sim=t_sim,
                                        min_trials=min_trials, specie="Marmoset", stage_col="stage",
                                        exclude=exclude)
            if max_sessions:
                d = d.cap_sessions(max_sessions, np.random.default_rng(int(os.environ.get("DESIGN_SEED", "0"))))
            per_stage[st] = d
        dset = AnimalDesignSet.build(per_stage)
        if kind == "local":
            cond = np.full(n_cohorts, stages.index(os.environ["STAGE"]), dtype=np.int8)
        else:
            cond = np.full(n_cohorts, (chunk - 1) % len(stages), dtype=np.int8)
        designs = [dset.designs[c] for c in cond]
        task = {"p_success": [MARMOSET_STAGE_TASK[stages[c]][0] for c in cond],
                "p_success_per_trial_fn": [MARMOSET_STAGE_TASK[stages[c]][1] for c in cond]}
        meta.update({"design_csv": data_path, "design_set": dset.to_dict(), "stages": list(stages),
                     "min_trials": min_trials, "exclude": list(exclude), "max_sessions": max_sessions,
                     "n_pulses": max_num_pulses()})
        layout_desc = (f"marmoset {[f'{st}:{d.group_counts()}/{d.n_sessions}' for st, d in per_stage.items()]} "
                       f"conditions {np.bincount(cond, minlength=len(stages)).tolist()} P={max_num_pulses()}")
    elif design_kind == "fixed":
        design = design_from_fit_csv(design_csv, groups=groups, t_sim=t_sim)
        designs = design
        meta["design"] = design.to_dict()
        layout_desc = f"fixed {design.group_counts()}"
    elif design_kind == "random":
        if kind == "local":
            raise SystemExit("KIND=local simulates the real cohort; use DESIGN=fixed")
        trials = os.environ.get("TRIALS", "pool")
        if trials == "pool":
            pool = trials_pool_from_fit_csv(design_csv, groups=groups, t_sim=t_sim)
        else:
            lo, hi = _range(trials)
            pool = tuple(range(lo, min(hi, t_sim) + 1))
        n_range = tuple(_range(s) for s in os.environ["N_RANGES"].split(","))
        sampler = DesignSampler(groups, n_range, pool, t_sim)
        designs = [sampler.sample(rng) for _ in range(n_cohorts)]
        meta["design_sampler"] = sampler.to_dict()
        layout_desc = f"random {dict(zip(groups, n_range))}"
    elif animal:
        data_path = os.environ.get("DATA_PATH", "mouse_cohort_62.csv")
        cohort_csv = os.environ.get("COHORT_CSV", data_path)
        stage = os.environ.get("STAGE", "80-20")
        max_sessions = int(os.environ.get("MAX_SESSIONS", "8"))
        design = animal_design_from_data(data_path, cohort_csv, stage=stage, groups=groups, t_sim=t_sim)
        if max_sessions:
            design = design.cap_sessions(max_sessions, np.random.default_rng(int(os.environ.get("DESIGN_SEED", "0"))))
        designs = design
        p_success = STAGE_CAT_P_SUCCESS[stage]
        task = {"p_success": p_success}
        meta.update({"design_csv": data_path, "design": design.to_dict(), "stage": stage,
                     "p_success": p_success, "n_pulses": max_num_pulses()})
        layout_desc = (f"animal {design.group_counts()} sessions={design.n_sessions} "
                       f"stage={stage} p_success={p_success} P={max_num_pulses()}")
    else:
        raise SystemExit(f"unknown DESIGN {design_kind!r}")
    meta.update({"phi_names": hp.phi_names(), "hyperprior": {"mu_sd": hp.mu_sd,
                 "sigma_median_frac": hp.sigma_median_frac, "sigma_log_sd": hp.sigma_log_sd,
                 **({"overrides": [list(o) for o in hp.overrides]} if hp.overrides else {}),
                 **({"session_level": True, "session_df": hp.session_df} if animal else {})}})
    print(f"model={model_name} design={layout_desc} t_sim={t_sim} t_bucket={t_bucket} "
          f"n_cohorts={n_cohorts} kind={kind} chunk={chunk} seed={seed}", flush=True)

    meta_path = os.path.join(out_dir, "design.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            if json.load(f) != json.loads(json.dumps(meta)):
                raise SystemExit(f"{meta_path} describes a different design/hyperprior")
    else:
        with open(meta_path + f".{chunk}.tmp", "w") as f:
            json.dump(meta, f)
        os.replace(meta_path + f".{chunk}.tmp", meta_path)

    phi = None
    if kind == "local":
        phi = np.load(os.environ["PHI_FILE"])["phi"][(chunk - 1) * n_cohorts: chunk * n_cohorts]
        if len(phi) != n_cohorts:
            raise SystemExit(f"PHI_FILE has no rows for chunk {chunk}")

    t0 = time.time()
    if animal:
        out = simulate_animal_cohorts(model_name, hp, designs, n_cohorts, seed=seed, phi=phi,
                                      t_bucket=t_bucket, **task)
        if marmoset:
            out["condition"] = cond.astype(np.int8)
    else:
        out = simulate_cohorts(model_name, hp, designs, n_cohorts, seed=seed, phi=phi, t_bucket=t_bucket)
    path = os.path.join(out_dir, f"{kind}_{chunk:04d}.npz")
    if storage == "split":
        x = out.pop("x")
        if not np.array_equal(x[..., 1:], np.round(x[..., 1:])):
            raise SystemExit("non-integer feature column; X_STORAGE=split would be lossy")
        out["x_rt"], out["x_int"] = x[..., 0], x[..., 1:].astype(np.int8)
    elif storage == "packed":
        out.update(pack_x(out.pop("x")))
    save = np.savez_compressed if os.environ.get("COMPRESS", "1") == "1" else np.savez
    save(path, **out, seed=seed)
    print(f"[done] {path}  {(time.time() - t0) / 60:.1f} min  storage={storage}", flush=True)


if __name__ == "__main__":
    main()
