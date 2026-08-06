#!/usr/bin/env python
"""Recompute group hypothesis tests after applying the collaborator's exclusion
criteria, WITHOUT refitting NPE.

Exclusions
----------
Marmosets: discard the 9 named animals if present (none are — no-op).
Mice     : keep only if accuracy on the LAST 200 trials of the 100-0 stage > 70%.
Humans   : within PMS, keep only subjects with >62% accuracy AND ~200 trials.

The per-subject posterior means already live in the group-output CSVs; only the
*set* of included subjects changes, so we simply filter those CSVs and re-run the
exact test functions copied from the fit scripts.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy import stats

ALLSPECIES = "ALLspecies_trials_combined.csv"
# AR models carry the extra autoregressive weights; no-AR models do not.
PARAM_NAMES = ["a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"]
PARAM_NAMES_NOAR = ["a0", "v", "B", "tau", "p_lapse"]

DISCARD_MARMOSETS = ["Florian", "Smoothie", "Polka", "Lysa", "Tyrion",
                     "Blanche", "Sage", "Chaco", "Lupin"]

# ---------------------------------------------------------------------------
# Test functions (verbatim from the fit scripts)
# ---------------------------------------------------------------------------

def group_pairwise_tests(df, groups, param_names=PARAM_NAMES):
    pairs = [(a, b) for i, a in enumerate(groups) for b in groups[i + 1:]]
    rows = []
    for a, b in pairs:
        for p in param_names:
            xa = df.loc[df["group"] == a, p].dropna().values
            xb = df.loc[df["group"] == b, p].dropna().values
            row = dict(group_a=a, group_b=b, param=p, n_a=len(xa), n_b=len(xb))
            if len(xa) >= 2 and len(xb) >= 2:
                t_res = stats.ttest_ind(xb, xa, equal_var=False, nan_policy="omit")
                mw = stats.mannwhitneyu(xb, xa, alternative="two-sided")
                pooled_sd = math.sqrt(((len(xa) - 1) * xa.var(ddof=1)
                                       + (len(xb) - 1) * xb.var(ddof=1))
                                      / max(1, (len(xa) + len(xb) - 2)))
                row.update(mean_a=float(xa.mean()), mean_b=float(xb.mean()),
                           sd_a=float(xa.std(ddof=1)), sd_b=float(xb.std(ddof=1)),
                           t_stat=float(t_res.statistic), t_p=float(t_res.pvalue),
                           mwu_stat=float(mw.statistic), mwu_p=float(mw.pvalue),
                           cohens_d=float((xb.mean() - xa.mean()) / pooled_sd) if pooled_sd > 0 else np.nan)
            else:
                row.update(mean_a=np.nan, mean_b=np.nan, sd_a=np.nan, sd_b=np.nan,
                           t_stat=np.nan, t_p=np.nan, mwu_stat=np.nan, mwu_p=np.nan, cohens_d=np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def group_anova(df, param_names=PARAM_NAMES):
    rows = []
    for p in param_names:
        sub = df[["group", p]].dropna().rename(columns={p: "y"})
        if sub["group"].nunique() < 2:
            rows.append(dict(param=p, error="insufficient groups")); continue
        groups_present = sorted(sub["group"].unique())
        arrays = [sub.loc[sub["group"] == g, "y"].values for g in groups_present]
        try:
            f_stat, f_p = stats.f_oneway(*arrays)
            kw_stat, kw_p = stats.kruskal(*arrays)
            rows.append(dict(param=p, n_groups=len(groups_present),
                             groups=",".join(groups_present),
                             f_stat=float(f_stat), f_p=float(f_p),
                             kw_stat=float(kw_stat), kw_p=float(kw_p)))
        except Exception as e:
            rows.append(dict(param=p, error=f"{e.__class__.__name__}: {e}"))
    return pd.DataFrame(rows)


def per_stage_group_tests(df, groups, param_names=PARAM_NAMES):
    pairs = [(a, b) for i, a in enumerate(groups) for b in groups[i + 1:]]
    rows = []
    for stage in sorted(df["stage"].unique()):
        sub = df[df["stage"] == stage]
        for a, b in pairs:
            for p in param_names:
                xa = sub.loc[sub["group"] == a, p].dropna().values
                xb = sub.loc[sub["group"] == b, p].dropna().values
                row = dict(stage=stage, group_a=a, group_b=b, param=p, n_a=len(xa), n_b=len(xb))
                if len(xa) >= 2 and len(xb) >= 2:
                    t_res = stats.ttest_ind(xb, xa, equal_var=False, nan_policy="omit")
                    mw = stats.mannwhitneyu(xb, xa, alternative="two-sided")
                    pooled_sd = math.sqrt(((len(xa) - 1) * xa.var(ddof=1)
                                           + (len(xb) - 1) * xb.var(ddof=1))
                                          / max(1, (len(xa) + len(xb) - 2)))
                    row.update(mean_a=float(xa.mean()), mean_b=float(xb.mean()),
                               t_stat=float(t_res.statistic), t_p=float(t_res.pvalue),
                               mwu_stat=float(mw.statistic), mwu_p=float(mw.pvalue),
                               cohens_d=float((xb.mean() - xa.mean()) / pooled_sd) if pooled_sd > 0 else np.nan)
                else:
                    row.update(mean_a=np.nan, mean_b=np.nan, t_stat=np.nan, t_p=np.nan,
                               mwu_stat=np.nan, mwu_p=np.nan, cohens_d=np.nan)
                rows.append(row)
    return pd.DataFrame(rows)


def cross_condition_anova(df, param_names=PARAM_NAMES):
    import statsmodels.formula.api as smf
    rows = []
    for p in param_names:
        sub = df[["animal", "group", "stage", p]].dropna().rename(columns={p: "y"})
        if sub["group"].nunique() < 2 or sub["stage"].nunique() < 2:
            rows.append(dict(param=p, error="insufficient factor levels")); continue
        try:
            mf = smf.ols("y ~ C(group) * C(stage)", data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["animal"]})
            tbl = mf.wald_test_terms(skip_single=False).summary_frame()
            row = dict(param=p, n_obs=len(sub), n_animals=sub["animal"].nunique(),
                       method="ols+cluster_robust", rsq=float(mf.rsquared))
            for term, idx in [("group_p", "C(group)"), ("stage_p", "C(stage)"),
                              ("interaction_p", "C(group):C(stage)")]:
                if idx in tbl.index:
                    r = tbl.loc[idx]
                    row[term] = float(r.get("P>chi2", r.get("pvalue", np.nan)))
                    row[term.replace("_p", "_chi2")] = float(r.get("chi2", r.get("statistic", np.nan)))
            rows.append(row)
        except Exception as e:
            rows.append(dict(param=p, error=f"{e.__class__.__name__}: {e}"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Exclusion-list builders (from raw trial data)
# ---------------------------------------------------------------------------

def mice_to_keep(raw):
    m = raw[(raw["specie"] == "Mouse") & (raw["stage_cat"] == "100-0")].copy()
    m = m.sort_values(["name", "session_datetime", "trial_datetime", "trial"])
    m["corr"] = (m["outcome"] == "correct").astype(float)
    acc = m.groupby("name")["corr"].apply(lambda g: g.tail(200).mean())
    keep = acc[acc > 0.70].index.tolist()
    drop = acc[acc <= 0.70].index.tolist()
    return set(keep), sorted(drop), acc


def pms_to_keep(raw):
    h = raw[(raw["specie"] == "Human") & (raw["group"] == "PMS")].copy()
    h["corr"] = (h["outcome"] == "correct").astype(float)
    r = h.groupby("name").agg(n=("corr", "size"), acc=("corr", "mean"))
    keep = r[(r["acc"] > 0.62) & (r["n"] >= 180)].index.tolist()
    drop = r[~((r["acc"] > 0.62) & (r["n"] >= 180))].index.tolist()
    return set(keep), sorted(drop), r


# ---------------------------------------------------------------------------

def main():
    raw = pd.read_csv(ALLSPECIES, low_memory=False)

    # ----- MARMOSETS -----
    marm = pd.read_csv("group_outputs_ar_120k/all_animals_all_stages.csv")
    present = [n for n in DISCARD_MARMOSETS if n in set(marm["animal"])]
    marm_f = marm[~marm["animal"].isin(DISCARD_MARMOSETS)].copy()
    print(f"[marmoset] discard names present: {present or 'NONE'} | "
          f"animals {marm['animal'].nunique()} -> {marm_f['animal'].nunique()}")
    per_stage_group_tests(marm_f, groups=["WT", "Shank3"]).to_csv(
        "group_outputs_ar_120k/per_stage_group_tests_FILTERED.csv", index=False)
    cross_condition_anova(marm_f).to_csv(
        "group_outputs_ar_120k/cross_condition_tests_FILTERED.csv", index=False)
    marm_f.to_csv("group_outputs_ar_120k/all_animals_all_stages_FILTERED.csv", index=False)

    # ----- MICE -----
    mice = pd.read_csv("group_outputs_mice/all_mice_all_stages.csv")
    keep_mice, drop_mice, _ = mice_to_keep(raw)
    mice_f = mice[mice["animal"].isin(keep_mice)].copy()
    print(f"[mouse] excluded {len(drop_mice)}: {drop_mice} | "
          f"animals {mice['animal'].nunique()} -> {mice_f['animal'].nunique()}")
    per_stage_group_tests(mice_f, groups=["WT", "SHANK3-HET", "SHANK3-HOM"]).to_csv(
        "group_outputs_mice/per_stage_group_tests_FILTERED.csv", index=False)
    cross_condition_anova(mice_f).to_csv(
        "group_outputs_mice/cross_condition_tests_FILTERED.csv", index=False)
    mice_f.to_csv("group_outputs_mice/all_mice_all_stages_FILTERED.csv", index=False)

    # ----- MICE (no-AR variant: lapse_noleak_mouse, 5 params) -----
    mice_noar = pd.read_csv("group_outputs_mice_noar/all_mice_all_stages.csv")
    mice_noar_f = mice_noar[mice_noar["animal"].isin(keep_mice)].copy()
    print(f"[mouse-noar] excluded {len(drop_mice)}: same 8 | "
          f"animals {mice_noar['animal'].nunique()} -> {mice_noar_f['animal'].nunique()}")
    per_stage_group_tests(mice_noar_f, groups=["WT", "SHANK3-HET", "SHANK3-HOM"],
                          param_names=PARAM_NAMES_NOAR).to_csv(
        "group_outputs_mice_noar/per_stage_group_tests_FILTERED.csv", index=False)
    cross_condition_anova(mice_noar_f, param_names=PARAM_NAMES_NOAR).to_csv(
        "group_outputs_mice_noar/cross_condition_tests_FILTERED.csv", index=False)
    mice_noar_f.to_csv("group_outputs_mice_noar/all_mice_all_stages_FILTERED.csv", index=False)

    # ----- HUMANS -----
    hum = pd.read_csv("group_outputs_humans/all_subjects.csv")
    keep_pms, drop_pms, _ = pms_to_keep(raw)
    # keep all TD/ASD; within PMS keep only surviving ids
    hum_f = hum[(hum["group"] != "PMS") | (hum["subject"].isin(keep_pms))].copy()
    print(f"[human] PMS excluded {len(drop_pms)}: {drop_pms} | "
          f"PMS {(hum['group']=='PMS').sum()} -> {(hum_f['group']=='PMS').sum()}")
    print("        group counts:", hum_f["group"].value_counts().to_dict())
    group_pairwise_tests(hum_f, groups=["TD", "ASD", "PMS"]).to_csv(
        "group_outputs_humans/group_pairwise_tests_FILTERED.csv", index=False)
    group_anova(hum_f).to_csv(
        "group_outputs_humans/group_anova_FILTERED.csv", index=False)
    hum_f.to_csv("group_outputs_humans/all_subjects_FILTERED.csv", index=False)

    print("\nWrote *_FILTERED.csv test outputs alongside the originals.")


if __name__ == "__main__":
    main()
