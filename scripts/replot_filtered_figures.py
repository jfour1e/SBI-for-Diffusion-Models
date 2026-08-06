#!/usr/bin/env python
"""Regenerate GROUP-LEVEL figures from the *_FILTERED.csv cohorts, without
re-fitting any subject. Per-subject PPC / posterior figures are unchanged by
the cohort filtering, so they are left as-is.

Run one species per process (keeps each fit-script's MODEL_NAME/PARAM_NAMES clean):
  MODEL_NAME=lapse_noleak_ar_human  python scripts/replot_filtered_figures.py humans
  MODEL_NAME=lapse_noleak_ar_mouse  python scripts/replot_filtered_figures.py mice
  MODEL_NAME=lapse_noleak_ar        python scripts/replot_filtered_figures.py marmosets

Outputs are written next to the originals with a _FILTERED suffix.
"""
from __future__ import annotations
import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")


def replot_humans():
    from fit_all_humans import plot_group_violins, plot_group_boxstrip
    OUT = "group_outputs_humans"
    df = pd.read_csv(f"{OUT}/all_subjects_FILTERED.csv")
    tests = pd.read_csv(f"{OUT}/group_pairwise_tests_FILTERED.csv")
    print(f"[humans] {df['subject'].nunique()} subjects | "
          f"{df['group'].value_counts().to_dict()}")
    plot_group_violins(df, tests, f"{OUT}/group_violins_FILTERED.png")
    plot_group_boxstrip(df, tests, f"{OUT}/group_box_strip_FILTERED.png")
    print(f"  wrote group_violins_FILTERED.png/.svg, group_box_strip_FILTERED.png/.svg")


def _replot_mice_dir(OUT):
    from fit_all_mice import plot_group_boxstrip, plot_stage_x_group_lines, ALL_STAGES
    df = pd.read_csv(f"{OUT}/all_mice_all_stages_FILTERED.csv")
    tests_xc = pd.read_csv(f"{OUT}/cross_condition_tests_FILTERED.csv")
    stages = [s for s in ALL_STAGES if s in set(df["stage"])]
    print(f"[{OUT}] {df['animal'].nunique()} animals | stages {stages}")
    plot_stage_x_group_lines(df, stages, tests_xc,
                             f"{OUT}/stage_x_group_lines_FILTERED.png")
    print("  wrote stage_x_group_lines_FILTERED.png")
    for stage in stages:
        sub = df[df["stage"] == stage]
        sd = os.path.join(OUT, "per_stage", stage)
        os.makedirs(sd, exist_ok=True)
        plot_group_boxstrip(sub, os.path.join(sd, "group_box_strip_FILTERED.png"),
                            title_suffix=f"(stage {stage})")
        print(f"  wrote per_stage/{stage}/group_box_strip_FILTERED.png")


def replot_mice():
    _replot_mice_dir("group_outputs_mice")


def replot_mice_noar():
    _replot_mice_dir("group_outputs_mice_noar")


def replot_marmosets():
    from fit_all_marmosets_all_stages import (
        plot_stage_x_group_lines, plot_stage_x_group_violins, ALL_STAGES,
        cross_condition_mixed_anova,
    )
    OUT = "group_outputs_ar_120k"
    df = pd.read_csv(f"{OUT}/all_animals_all_stages_FILTERED.csv")
    tests = pd.read_csv(f"{OUT}/cross_condition_tests_FILTERED.csv")
    stages = [s for s in ALL_STAGES if s in set(df["stage"])]
    print(f"[marmosets] {df['animal'].nunique()} animals | stages {stages} "
          f"(cohort unchanged by filtering)")
    plot_stage_x_group_lines(df, stages, tests,
                             f"{OUT}/stage_x_group_lines_FILTERED.png")
    plot_stage_x_group_violins(df, stages,
                               f"{OUT}/stage_x_group_violins_FILTERED.png")
    print("  wrote stage_x_group_lines_FILTERED.png, stage_x_group_violins_FILTERED.png")


DISPATCH = {"humans": replot_humans, "mice": replot_mice,
            "mice_noar": replot_mice_noar, "marmosets": replot_marmosets}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in DISPATCH:
        sys.exit(f"usage: {sys.argv[0]} {{{'|'.join(DISPATCH)}}}")
    DISPATCH[sys.argv[1]]()
