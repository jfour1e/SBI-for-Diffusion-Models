#!/usr/bin/env python
"""Fit a (possibly ensembled) cohort NPE to the real human cohort.

Builds the observed cohort, samples p(phi | cohort), and writes posterior draws for the local
calibration check (KIND=local simulations). A network trained on a fixed design requires the
real cohort to match it; one trained on random designs takes any cohort whose group sizes lie
inside its training ranges (DESIGN_CSV gives the subjects).

Env vars:
  RUN_DIR      output location (default cohort_npe_runs/run100k); writes real/
  RUN_DIRS     colon-separated member runs (default RUN_DIR alone)
  DATA_PATH    default human_cohort_geode_171.csv
  DESIGN_CSV   stage-1 all_subjects.csv naming the real subjects (random-design networks only;
               default group_outputs_humans_geode171/all_subjects.csv)
  CORPUS_DIR   default cohort_corpus/lapse_noleak_ar_human_v2 (for the x sanity check)
  N_POST       posterior samples (default 20000)
  N_LOCAL      draws written to local_phi.npz (default 256)
  N_POST_UNIT  per-subject posterior samples, unit-head networks only (default 2000)
  REF_GROUP    default TD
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
from cohort_npe_train import batch_x, load_files, read_meta, split_files  # noqa: E402

from sbi_for_diffusion_models.cohort_npe import CohortDesign, design_from_fit_csv  # noqa: E402
from sbi_for_diffusion_models.data_simulator import trial_feature_dim  # noqa: E402
from sbi_for_diffusion_models.hierarchical.transforms import to_constrained  # noqa: E402
from sbi_for_diffusion_models.load_human import load_human_sessions  # noqa: E402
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


def real_design(layout, design_csv: str) -> CohortDesign:
    if isinstance(layout, CohortDesign):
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
    out_dir = os.path.join(run_dir, "real")
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    nets, layout, hp = load_members(run_dirs, dev)
    design = real_design(layout, design_csv)
    print(f"real cohort {design.group_counts()} (training layout: {type(layout).__name__})", flush=True)
    ref = design.groups.index(os.environ.get("REF_GROUP", "TD"))
    x = observed_cohort(design, data_path)

    va = load_files(split_files(corpus_dir, "val")[:1], read_meta(corpus_dir))
    va_x = batch_x(va, np.arange(va["phi"].shape[0]), torch.device("cpu")).numpy()
    keep_sim = np.arange(va_x.shape[2])[None, None, :] < va["n_trials"][..., None]
    keep = np.arange(design.t_sim)[None, :] < design.n_trials[:, None]
    for name, j in (("log_rt", 0), ("choice", 1), ("prev_choice", 2), ("prev_outcome", 3)):
        sim = va_x[keep_sim][:, j]
        print(f"  {name:13s} real mean {x[0][keep][:, j].mean():+.3f} sd {x[0][keep][:, j].std():.3f} | "
              f"sim mean {sim.mean():+.3f} sd {sim.std():.3f}", flush=True)

    n_trials = torch.as_tensor(design.n_trials, device=dev)[None]
    group_idx = torch.as_tensor(design.group_idx, device=dev)[None]
    post = sample_mixture(nets, torch.as_tensor(x, device=dev), n_trials, group_idx, n_post)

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
                   "n_post": n_post, "n_local": n_local}, f, indent=1)

    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summ.round(3).to_string(index=False))
        print(nat.round(3).to_string(index=False))

    if not nets[0].unit_head:
        return
    zs = sample_units_mixture(nets, torch.as_tensor(x, device=dev), n_trials, group_idx, n_post_unit)
    np.savez(os.path.join(out_dir, "posterior_units_real.npz"), z=zs, subjects=np.array(design.subjects),
             group_idx=design.group_idx, n_trials=design.n_trials)
    rows = []
    for i, subj in enumerate(design.subjects):
        theta = to_constrained(zs[:, i, :], hp.unit_prior.kinds)
        for d, p in enumerate(hp.unit_prior.param_names):
            lo, med, hi = np.percentile(theta[:, d], [5, 50, 95])
            rows.append({"subject": subj, "group": design.groups[design.group_idx[i]],
                         "n_trials": int(design.n_trials[i]), "param": p,
                         "median": med, "q05": lo, "q95": hi})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "unit_posterior.csv"), index=False)
    print(f"wrote per-subject posteriors for {design.n_units} subjects", flush=True)


if __name__ == "__main__":
    main()
