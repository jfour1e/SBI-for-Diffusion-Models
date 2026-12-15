#!/usr/bin/env python
"""Fit a (possibly ensembled) cohort NPE to the real cohort (humans, or mice / marmosets for animal networks).

Builds the observed cohort, samples p(phi | cohort), and writes posterior draws for the local
calibration check (KIND=local simulations). A network trained on a fixed design requires the
real cohort to match it; one trained on random designs takes any cohort whose group sizes lie
inside its training ranges (DESIGN_CSV gives the subjects).

Env vars:
  RUN_DIR      output location (default cohort_npe_runs/run100k); writes real/ (real_<STAGE>/ for
               multi-condition networks)
  STAGE        condition to fit, required for networks trained on several conditions
  RUN_DIRS     colon-separated member runs (default RUN_DIR alone)
  DATA_PATH    default human_cohort_geode_171.csv; animal networks default to the corpus design_csv
  DESIGN_CSV   stage-1 all_subjects.csv naming the real subjects (random-design networks only;
               default group_outputs_humans_geode171/all_subjects.csv)
  CORPUS_DIR   default cohort_corpus/lapse_noleak_ar_human_v2 (for the x sanity check)
  N_POST       posterior samples (default 20000)
  N_LOCAL      draws written to local_phi.npz (default 256)
  N_POST_UNIT  per-subject posterior samples, unit-head networks only (default 2000)
  REF_GROUP    default TD
  DESIGN_EXCLUDE  multi-condition networks: rebuild the real design from the data, excluding these
               colon-separated animals (empty = none) instead of using the training design
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from cohort_npe_eval import load_members, quantities, sample_mixture, sample_units_mixture  # noqa: E402
from cohort_npe_train import batch_x, is_animal, load_files, read_meta, split_files  # noqa: E402

from sbi_for_diffusion_models.cohort_npe import (  # noqa: E402
    AnimalCohortDesign, AnimalDesignSet, CohortDesign, animal_design_from_data, design_from_fit_csv,
)
from sbi_for_diffusion_models.cohort_npe.design_animal import SESSION_SEP  # noqa: E402
from sbi_for_diffusion_models.data_simulator import trial_feature_dim  # noqa: E402
from sbi_for_diffusion_models.hierarchical.transforms import to_constrained  # noqa: E402
from sbi_for_diffusion_models.load_human import load_human_sessions  # noqa: E402
from sbi_for_diffusion_models.load_marmoset import load_marmoset_sessions  # noqa: E402
from sbi_for_diffusion_models.load_mouse import load_mouse_sessions  # noqa: E402
from sbi_for_diffusion_models.models.rt_choice_model import max_num_pulses  # noqa: E402
from sbi_for_diffusion_models.provenance import file_provenance  # noqa: E402


def observed_cohort(design, data_path: str) -> np.ndarray:
    """(1, N, t_sim, F) float32, first t_sim trials per subject, zero-padded."""
    F = trial_feature_dim(max_num_pulses(), ar=True)
    x = np.zeros((1, design.n_units, design.t_sim, F), dtype=np.float32)
    for i, subj in enumerate(design.subjects):
        sessions, _ = load_human_sessions(data_path, subject=subj, autoregressive=True,
                                          test_only=True, drop_omissions=True)
        xs = sessions[0].numpy().reshape(-1, F)
        n = min(len(xs), design.t_sim)
        if n != design.n_trials[i]:
            raise SystemExit(f"{subj}: {n} trials, design expects {design.n_trials[i]}")
        x[0, i, :n] = xs[:n]
    return x


def observed_animal_cohort(design: AnimalCohortDesign, data_path: str, stage: str,
                           min_trials: int | None = None) -> np.ndarray:
    """(1, S, t_sim, F) float32 over the design's sessions, zero-padded; `min_trials` selects the
    marmoset loader."""
    F = trial_feature_dim(max_num_pulses(), ar=True)
    x = np.zeros((1, design.n_sessions, design.t_sim, F), dtype=np.float32)
    by_animal: dict[str, dict[str, np.ndarray]] = {}
    for i, sid in enumerate(design.sessions):
        animal, sess_dt = sid.split(SESSION_SEP, 1)
        if animal not in by_animal:
            if min_trials is None:
                sessions, meta = load_mouse_sessions(data_path, animal, stage, autoregressive=True)
            else:
                sessions, meta = load_marmoset_sessions(data_path, animal, stage, autoregressive=True,
                                                        min_trials=min_trials)
            by_animal[animal] = {str(m["session_datetime"]): s.numpy().reshape(-1, F) for s, m in zip(sessions, meta)}
        xs = by_animal[animal][sess_dt]
        n = min(len(xs), design.t_sim)
        if n != design.n_trials[i]:
            raise SystemExit(f"{sid}: {n} trials, design expects {design.n_trials[i]}")
        x[0, i, :n] = xs[:n]
    return x


def real_design(layout, design_csv: str, stage: str | None = None):
    if isinstance(layout, AnimalDesignSet):
        if stage not in layout.conditions:
            raise SystemExit(f"STAGE must be one of {layout.conditions}")
        return layout[stage]
    if isinstance(layout, (CohortDesign, AnimalCohortDesign)):
        return layout
    design = design_from_fit_csv(design_csv, groups=layout.groups, t_sim=layout.t_sim)
    outside = layout.contains(design)
    if outside:
        raise SystemExit(f"real group sizes outside the training ranges (n, lo, hi): {outside}")
    return design


def main() -> None:
    run_dir = os.environ.get("RUN_DIR", "cohort_npe_runs/run100k")
    run_dirs = os.environ.get("RUN_DIRS", run_dir).split(":")
    data_path = os.environ.get("DATA_PATH", "human_cohort_geode_171.csv")
    design_csv = os.environ.get("DESIGN_CSV", "group_outputs_humans_geode171/all_subjects.csv")
    corpus_dir = os.environ.get("CORPUS_DIR", "cohort_corpus/lapse_noleak_ar_human_v2")
    n_post = int(os.environ.get("N_POST", "20000"))
    n_local = int(os.environ.get("N_LOCAL", "256"))
    n_post_unit = int(os.environ.get("N_POST_UNIT", "2000"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    nets, layout, hp = load_members(run_dirs, dev)
    meta = read_meta(corpus_dir)
    multi = isinstance(layout, AnimalDesignSet)
    stage = os.environ.get("STAGE")
    design = real_design(layout, design_csv, stage)
    if multi and "DESIGN_EXCLUDE" in os.environ:
        src = os.environ.get("DATA_PATH", meta["design_csv"])
        design = animal_design_from_data(
            src, src, stage=stage, groups=layout.groups, t_sim=layout.t_sim, min_trials=int(meta["min_trials"]),
            specie="Marmoset", stage_col="stage",
            exclude=[a for a in os.environ["DESIGN_EXCLUDE"].split(":") if a])
    out_dir = os.path.join(run_dir, f"real_{stage}" if multi else "real")
    os.makedirs(out_dir, exist_ok=True)
    animal = is_animal(layout)
    print(f"real cohort {design.group_counts()} (training layout: {type(layout).__name__})", flush=True)
    ref = design.groups.index(os.environ.get("REF_GROUP", "WT" if animal else "TD"))
    if animal:
        data_path = os.environ.get("DATA_PATH", meta["design_csv"])
        if multi:
            x = observed_animal_cohort(design, data_path, stage, int(meta["min_trials"]))
        else:
            x = observed_animal_cohort(design, data_path, meta["stage"])
        design_t = tuple(torch.as_tensor(a, device=dev)[None] for a in
                         (design.n_trials, design.session_animal_idx, design.animal_group_idx))
        unit_ids, unit_groups = design.sessions, [design.groups[g] for g in design.animal_group_idx[design.session_animal_idx]]
    else:
        x = observed_cohort(design, data_path)
        design_t = tuple(torch.as_tensor(a, device=dev)[None] for a in (design.n_trials, design.group_idx))
        unit_ids, unit_groups = design.subjects, [design.groups[g] for g in design.group_idx]

    for f in split_files(corpus_dir, "val"):
        va = load_files([f], meta)
        if not multi or (va["condition"] == layout.conditions.index(stage)).any():
            break
    va_idx = np.arange(va["phi"].shape[0])
    if multi:
        va_idx = va_idx[va["condition"] == layout.conditions.index(stage)]
        va = {k: (v[va_idx] if k != "n_pulses" else v) for k, v in va.items()}
        va_idx = np.arange(len(va_idx))
    va_x = batch_x(va, va_idx, torch.device("cpu")).numpy()
    keep_sim = np.arange(va_x.shape[2])[None, None, :] < va["n_trials"][..., None]
    keep = np.arange(design.t_sim)[None, :] < design.n_trials[:, None]
    for name, j in (("log_rt", 0), ("choice", 1), ("prev_choice", 2), ("prev_outcome", 3)):
        sim = va_x[keep_sim][:, j]
        print(f"  {name:13s} real mean {x[0][keep][:, j].mean():+.3f} sd {x[0][keep][:, j].std():.3f} | "
              f"sim mean {sim.mean():+.3f} sd {sim.std():.3f}", flush=True)

    post = sample_mixture(nets, torch.as_tensor(x, device=dev), design_t, n_post)

    q, names = quantities(post, hp, ref)
    rows = []
    for j, name in enumerate(names):
        lo, med, hi = np.percentile(q[:, j], [5, 50, 95])
        rows.append({"quantity": name, "mean": q[:, j].mean(), "sd": q[:, j].std(),
                     "q05": lo, "q50": med, "q95": hi, "p_gt0": (q[:, j] > 0).mean()})
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, "summary_phi.csv"), index=False)

    mu, sigma = hp.split(post)
    rows = []
    for g, grp in enumerate(design.groups):
        theta = to_constrained(mu[:, g, :], hp.unit_prior.kinds)
        for d, p in enumerate(hp.unit_prior.param_names):
            lo, med, hi = np.percentile(theta[:, d], [5, 50, 95])
            rows.append({"group": grp, "param": p, "median": med, "q05": lo, "q95": hi})
    nat = pd.DataFrame(rows)
    nat.to_csv(os.path.join(out_dir, "group_typical_subject.csv"), index=False)

    rng = np.random.default_rng(0)
    np.savez(os.path.join(out_dir, "posterior_real.npz"), post=post)
    np.savez(os.path.join(out_dir, "local_phi.npz"),
             phi=post[rng.choice(len(post), n_local, replace=False)])
    with open(os.path.join(out_dir, "design.json"), "w") as f:
        json.dump(design.to_dict(), f)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump({"run_dirs": run_dirs, "inputs": [file_provenance(data_path, role="trials_csv")],
                   "groups": design.group_counts(), "training_layout": type(layout).__name__,
                   **({"stage": stage} if multi else {}),
                   "n_units": len(unit_ids), "n_post": n_post, "n_local": n_local}, f, indent=1)

    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summ.round(3).to_string(index=False))
        print(nat.round(3).to_string(index=False))

    if not nets[0].unit_head:
        return
    levels = [("units", "unit", unit_ids, unit_groups, design.n_trials)]
    if animal:
        levels.append(("animals", "animal", design.animals, [design.groups[g] for g in design.animal_group_idx], None))
    xt = torch.as_tensor(x, device=dev)
    for level, name, ids, grps, nt in levels:
        zs = sample_units_mixture(nets, xt, design_t, n_post_unit, level)
        np.savez(os.path.join(out_dir, f"posterior_{level}_real.npz"), z=zs, ids=np.array(ids), groups=np.array(grps))
        rows = []
        for i, uid in enumerate(ids):
            theta = to_constrained(zs[:, i, :], hp.unit_prior.kinds)
            for d, p in enumerate(hp.unit_prior.param_names):
                lo, med, hi = np.percentile(theta[:, d], [5, 50, 95])
                rows.append({name: uid, "group": grps[i], **({"n_trials": int(nt[i])} if nt is not None else {}),
                             "param": p, "median": med, "q05": lo, "q95": hi})
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{name}_posterior.csv"), index=False)
        print(f"wrote per-{name} posteriors for {len(ids)} {level}", flush=True)


if __name__ == "__main__":
    main()
