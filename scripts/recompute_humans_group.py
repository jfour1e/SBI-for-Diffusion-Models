#!/usr/bin/env python
"""Regenerate the HUMAN group-level outputs (unfiltered + PMS-filtered) from the
current per-subject means, without re-fitting any subject.

Use after new subjects have been fit and merged into
group_outputs_humans/all_subjects.csv (e.g. GEO305/GEO306).

Reuses the verbatim test functions (recompute_filtered_tests) and plot functions
(fit_all_humans) so the numbers/figures match the originals exactly. The master
ALLspecies_trials_combined.csv is NOT touched: inclusion for the newly-added
subjects is evaluated from their standalone combined-format export and unioned
with the subjects already surviving in all_subjects_FILTERED.csv.
"""
from __future__ import annotations
import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(__file__))

from recompute_filtered_tests import group_pairwise_tests, group_anova, pms_to_keep
from fit_all_humans import plot_group_violins, plot_group_boxstrip

OUT = "group_outputs_humans"
GROUPS = ["TD", "ASD", "PMS"]
ALPHA = 0.05  # omnibus threshold gating the pairwise post-hoc
# combined-format exports for subjects not yet in the master CSV
NEW_SUBJECT_CSVS = ["new_humans_GEO305_GEO306_combined.csv"]


def anova_then_pairwise(df, groups, alpha=ALPHA):
    """Protected post-hoc: nonparametric Kruskal-Wallis omnibus per parameter,
    then pairwise tests ONLY for parameters whose omnibus is significant. KW is
    used (rather than the parametric F-test) because the small, non-normal groups
    (esp. PMS) violate ANOVA assumptions; the Mann-Whitney U pairwise columns are
    the matching nonparametric follow-up.

    Returns (anova_df, pairwise_df, sig). anova_df keeps both omnibus tests
    (f_stat/f_p and kw_stat/kw_p) and gains a `posthoc` column recording the
    gating decision; pairwise_df contains rows only for the gated-in params.
    """
    anova = group_anova(df).copy()
    sig = set(anova.loc[anova.get("kw_p", 1.0) < alpha, "param"])
    anova["posthoc"] = anova["param"].apply(
        lambda p: "run" if p in sig else f"skipped (Kruskal-Wallis p>={alpha})")
    pairwise = group_pairwise_tests(df, groups)
    pairwise = pairwise[pairwise["param"].isin(sig)].reset_index(drop=True)
    return anova, pairwise, sorted(sig)


def _write(df, anova, tests, sig, suffix):
    df.to_csv(f"{OUT}/all_subjects{suffix}.csv", index=False)
    anova.to_csv(f"{OUT}/group_anova{suffix}.csv", index=False)
    tests.to_csv(f"{OUT}/group_pairwise_tests{suffix}.csv", index=False)
    plot_group_violins(df, tests, f"{OUT}/group_violins{suffix}.png")
    plot_group_boxstrip(df, tests, f"{OUT}/group_box_strip{suffix}.png")
    print(f"  Kruskal-Wallis-significant params (pairwise computed): {sig or 'NONE'}")
    print(f"  wrote all_subjects{suffix}.csv, group_anova{suffix}.csv, "
          f"group_pairwise_tests{suffix}.csv, group_violins{suffix}.png/.svg, "
          f"group_box_strip{suffix}.png/.svg")


def main() -> None:
    df = pd.read_csv(f"{OUT}/all_subjects.csv")
    print(f"[unfiltered] {len(df)} subjects | {df['group'].value_counts().to_dict()}")
    anova, tests, sig = anova_then_pairwise(df, GROUPS)
    _write(df, anova, tests, sig, "")

    # Filtered: keep all TD/ASD; within PMS keep the previously-surviving set
    # plus any newly-added subject that passes the same inclusion rule.
    prev_kept_pms = set(
        pd.read_csv(f"{OUT}/all_subjects_FILTERED.csv")
        .query("group == 'PMS'")["subject"]
    )
    keep_new = set()
    for path in NEW_SUBJECT_CSVS:
        k, _drop, _r = pms_to_keep(pd.read_csv(path, low_memory=False))
        keep_new |= k
    keep_pms = prev_kept_pms | keep_new
    df_f = df[(df["group"] != "PMS") | (df["subject"].isin(keep_pms))].copy()
    print(f"[filtered]   {len(df_f)} subjects | {df_f['group'].value_counts().to_dict()} "
          f"| PMS kept: prev {len(prev_kept_pms)} + new {sorted(keep_new)}")
    anova_f, tests_f, sig_f = anova_then_pairwise(df_f, GROUPS)
    _write(df_f, anova_f, tests_f, sig_f, "_FILTERED")


if __name__ == "__main__":
    main()
