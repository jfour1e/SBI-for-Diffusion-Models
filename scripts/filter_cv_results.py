#!/usr/bin/env python
"""Filter the stored held-out cross-validation results (method cv5_lognormal:
per-trial log predictive density, NOT PSIS-LOO ELPD) to the collaborator's
retained cohorts, and re-aggregate the by-group x model summary + win counts.

No model reload / recompute — the per-cell CV numbers do not depend on which
*other* animals are included, so we just drop excluded animals and re-tabulate.
Writes *_FILTERED.csv next to the originals in each model_comparison_* dir.
"""
from __future__ import annotations
import pandas as pd

DROP_MICE = {"F11-UM", "F34-UM", "F35-UM", "M10-UM", "M18-UM", "M19-UM", "M22-UM", "M29-UM"}

# Humans: keep ONLY the exact subject IDs retained in the posterior-means set,
# so the CV cohort matches the fitting cohort (rather than the compare-loader's
# slightly different inclusion). This intersection drops the 2 excluded PMS and
# any other compare-only subjects.
_HUMAN_KEEP = set(pd.read_csv("group_outputs_humans/all_subjects_FILTERED.csv")["subject"])

# (species, dir, drop_set, keep_set) — keep_set=None means "no positive filter".
JOBS = [
    ("mouse", "model_comparison_mouse", DROP_MICE, None),
    ("marmoset", "model_comparison_marmoset", set(), None),
    ("human", "model_comparison_human", set(), _HUMAN_KEEP),
]


def main():
    for species, d, drop, keep in JOBS:
        src = f"{d}/per_cell_comparison.csv"
        df = pd.read_csv(src)
        before = df["animal"].nunique()
        df = df[~df["animal"].isin(drop)].copy()
        if keep is not None:
            df = df[df["animal"].isin(keep)].copy()
        print(f"[{species}] animals {before} -> {df['animal'].nunique()} "
              f"| method {df['elpd_method'].dropna().unique().tolist()}")

        df.to_csv(f"{d}/per_cell_comparison_FILTERED.csv", index=False)

        # per-trial held-out log predictive density by group x model
        tbl = (df.groupby(["group", "model"])["elpd_per_trial"]
                 .agg(["mean", "std", "count"]).reset_index())
        tbl.to_csv(f"{d}/elpd_per_trial_by_group_FILTERED.csv", index=False)

        # model-selection win counts (per-cell 'selected' is cohort-independent)
        if "selected" in df.columns:
            wins = (df[df["selected"] == True]
                    .groupby(["group", "winner_model"]).size()
                    .rename("n_cells_won").reset_index())
            wins.to_csv(f"{d}/win_counts_by_group_FILTERED.csv", index=False)
        print(tbl.round(4).to_string(index=False))
        print()


if __name__ == "__main__":
    main()
