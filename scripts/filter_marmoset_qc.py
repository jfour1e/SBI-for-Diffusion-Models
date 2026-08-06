#!/usr/bin/env python
"""Compute the FILTERED marmoset group outputs as the QC-passing subset.

"Filtered" = keep only cells whose QC-passing pooled trial count clears the fit
floor, using the collaborator's per-trial `passes_our_acc_trial_QC` flag in
ALLspecies_trials_FINAL.csv.gz. For marmosets this is a clean per-cell operation
(no cell is partially QC'd — every cell is either fully kept or fully dropped),
so no refitting is needed: we just subset the already-fitted per-cell table and
re-run the exact test/plot functions.

Empirically the only QC-excluded animal is Nathanial (all his trials fail QC).

Usage:
    OUTDIR=group_outputs_ar_120k_anylen python scripts/filter_marmoset_qc.py
"""
from __future__ import annotations
import os, sys
os.environ.setdefault("MODEL_NAME", "lapse_noleak_ar")

import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import fit_all_marmosets_all_stages as F

OUTDIR = os.environ.get("OUTDIR", "group_outputs_ar_120k_anylen")
FINAL = os.environ.get("FINAL_CSV", "ALLspecies_trials_FINAL.csv.gz")
MIN_POOLED = int(os.environ.get("MIN_POOLED", "64"))


def qc_pass_cells() -> set[tuple[str, str]]:
    d = pd.read_csv(FINAL, usecols=["name", "specie", "stage",
                                    "passes_our_acc_trial_QC"], low_memory=False)
    d = d[(d["specie"] == "Marmoset") & d["stage"].isin(F.ALL_STAGES)]
    qc = d[d["passes_our_acc_trial_QC"]].groupby(["name", "stage"]).size()
    return {tuple(k) for k, n in qc.items() if n >= MIN_POOLED}


def main() -> None:
    means_csv = f"{OUTDIR}/all_animals_all_stages.csv"
    df = pd.read_csv(means_csv)
    keep = qc_pass_cells()
    mask = [(r.animal, r.stage) in keep for r in df.itertuples()]
    df_f = df[mask].copy().reset_index(drop=True)

    dropped = df[[not m for m in mask]]
    print(f"[QC filter] {len(df)} -> {len(df_f)} cells "
          f"({df.animal.nunique()} -> {df_f.animal.nunique()} animals)")
    print(f"  dropped cells: {sorted(map(tuple, dropped[['animal','stage']].values))}")
    print(f"  per-stage n (filtered): "
          f"{df_f.groupby('stage')['animal'].nunique().to_dict()}")

    df_f.to_csv(f"{OUTDIR}/all_animals_all_stages_FILTERED.csv", index=False)
    F.per_stage_group_tests(df_f).to_csv(
        f"{OUTDIR}/per_stage_group_tests_FILTERED.csv", index=False)
    tests_xc = F.cross_condition_mixed_anova(df_f)
    tests_xc.to_csv(f"{OUTDIR}/cross_condition_tests_FILTERED.csv", index=False)
    F.plot_stage_x_group_lines(df_f, F.ALL_STAGES, tests_xc,
                               f"{OUTDIR}/stage_x_group_lines_FILTERED.png")
    F.plot_stage_x_group_violins(df_f, F.ALL_STAGES,
                                 f"{OUTDIR}/stage_x_group_violins_FILTERED.png")
    print(f"Wrote *_FILTERED.csv + FILTERED figures in {OUTDIR}")


if __name__ == "__main__":
    main()
