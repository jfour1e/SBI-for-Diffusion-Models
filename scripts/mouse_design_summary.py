"""Print the real mouse AnimalCohortDesign (sessions per animal, trials per session), before and after a session cap.

Usage:
  SPECIES=mouse PYTHONPATH=src python scripts/mouse_design_summary.py
  DATA_PATH / COHORT_CSV (default mouse_cohort_62.csv), STAGE (80-20), T_SIM (384), MIN_TRIALS (64),
  MAX_SESSIONS (8), SEED (0).
"""
from __future__ import annotations

import os

import numpy as np

from sbi_for_diffusion_models.cohort_npe.design_animal import AnimalCohortDesign, animal_design_from_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _summary(label: str, d: AnimalCohortDesign, raw_trials: np.ndarray) -> None:
    spa = d.sessions_per_animal()
    print(f"== {label}: {d.n_groups} groups, {d.n_animals} animals, {d.n_sessions} sessions, t_sim={d.t_sim}")
    print(f"  animals per group: {d.group_counts()}")
    print(f"  sessions per animal: min={spa.min()} median={np.median(spa):g} max={spa.max()} total={spa.sum()}")
    print(f"  trials per session (raw): min={raw_trials.min()} median={np.median(raw_trials):g} max={raw_trials.max()}")
    print(f"  fraction of sessions with > {d.t_sim} trials: {(raw_trials > d.t_sim).mean():.3f}")
    print(f"  trials per session (capped): min={d.n_trials.min()} median={np.median(d.n_trials):g} "
          f"max={d.n_trials.max()} total={d.n_trials.sum()}")


def main() -> None:
    data_path = os.environ.get("DATA_PATH", os.path.join(ROOT, "mouse_cohort_62.csv"))
    cohort_csv = os.environ.get("COHORT_CSV", data_path)
    stage = os.environ.get("STAGE", "80-20")
    t_sim = int(os.environ.get("T_SIM", "384"))
    min_trials = int(os.environ.get("MIN_TRIALS", "64"))
    max_sessions = int(os.environ.get("MAX_SESSIONS", "8"))
    seed = int(os.environ.get("SEED", "0"))

    kw = dict(stage=stage, min_trials=min_trials)
    design = animal_design_from_data(data_path, cohort_csv, t_sim=t_sim, **kw)
    raw = animal_design_from_data(data_path, cohort_csv, t_sim=1 << 30, **kw).n_trials
    print(f"data={data_path} cohort={cohort_csv} stage={stage} min_trials={min_trials}")
    _summary("all sessions", design, raw)

    capped = design.cap_sessions(max_sessions, np.random.default_rng(seed))
    keep = np.isin(np.asarray(design.sessions), np.asarray(capped.sessions))
    _summary(f"cap_sessions({max_sessions}, seed={seed})", capped, raw[keep])


if __name__ == "__main__":
    main()
