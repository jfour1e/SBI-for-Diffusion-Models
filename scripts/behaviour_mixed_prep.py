"""Build trial-level marmoset and human tables for the mixed-effects analysis,
restricted to the fitted sessions/subjects.

Writes trials_marmoset.csv.gz, trials_human.csv.gz and cohort_check.csv to OUTDIR.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/behaviour_mixed_prep.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUTDIR = os.environ.get("OUTDIR", "hierarchical/behaviour_mixed_models")
MARM_CSV = os.environ.get(
    "MARM_CSV", "/projectnb/ssmsvi/rsenne/data_marmoset/marmoset_data.csv.gz"
)
HUMAN_CSV = os.environ.get("HUMAN_CSV", "ALLspecies_trials_FINAL.csv.gz")
MARM_UNITS = os.environ.get("MARM_UNITS", "group_outputs_sessions_v2ann2/all_sessions.csv")
HUMAN_UNITS = os.environ.get("HUMAN_UNITS", "group_outputs_humans_v2ann/all_subjects.csv")
ENGAGE_CSV = os.environ.get(
    "ENGAGE_CSV",
    "for_ryan_2026-07-26/for_ryan_2026-07-26/marmoset_session_engagement.csv",
)
OLD_MARM_UNITS = "hierarchical/behaviour_vs_params/behaviour_units_marmoset.csv"
OLD_HUMAN_UNITS = "hierarchical/behaviour_vs_params/behaviour_units_human.csv"

# nominal fraction of flashes on the correct side per stage (randomProb excluded)
STAGE_PSUCCESS = {
    "100-0": 1.00, "90-10": 0.90, "80-20": 0.80,
    "70-30": 0.70, "60-40": 0.60,
}
STAGE_ORDER = ["100-0", "90-10", "80-20", "70-30", "60-40", "randomProb"]


def marmoset_trials(checks: list) -> pd.DataFrame:
    units = pd.read_csv(MARM_UNITS)
    checks.append(dict(species="marmoset", item="fitted sessions", value=len(units)))
    checks.append(dict(species="marmoset", item="fitted animals",
                       value=units.animal.nunique()))

    df = pd.read_csv(
        MARM_CSV, compression="infer",
        usecols=["name", "group", "stage", "sex", "session_datetime",
                 "trial", "choice", "outcome", "rt", "correct_side",
                 "numflashleft", "numflashright"],
    ).rename(columns={"name": "animal"})
    checks.append(dict(species="marmoset", item="raw trials", value=len(df)))

    ukey = pd.MultiIndex.from_frame(units[["animal", "stage", "session_datetime"]])
    dkey = pd.MultiIndex.from_frame(df[["animal", "stage", "session_datetime"]])
    df = df[dkey.isin(ukey)].copy()
    checks.append(dict(species="marmoset", item="trials in fitted sessions",
                       value=len(df)))

    df["correct"] = (df.choice == df.correct_side).astype(int)
    checks.append(dict(species="marmoset", item="correct != outcome mismatches",
                       value=int((df.correct != (df.outcome == "correct")).sum())))

    df["rt"] = df.rt.astype(float)
    n0 = len(df)
    df = df[np.isfinite(df.rt) & (df.rt > 0)].copy()
    checks.append(dict(species="marmoset", item="trials dropped (rt<=0/nonfinite)",
                       value=n0 - len(df)))
    df["log_rt"] = np.log(df.rt)
    df["chose_right"] = (df.choice == "right").astype(int)

    # realised trial-level evidence strength (fraction on the majority side)
    tot = df.numflashleft + df.numflashright
    df["evid"] = np.where(tot > 0,
                          df[["numflashleft", "numflashright"]].max(axis=1) / tot,
                          np.nan)

    # engagement label from the fitted-session table
    df["session"] = df.animal + "|" + df.stage + "|" + df.session_datetime
    eng = units.set_index(["animal", "stage", "session_datetime"]).engaged
    df["engaged"] = eng.reindex(
        pd.MultiIndex.from_frame(df[["animal", "stage", "session_datetime"]])
    ).to_numpy()
    checks.append(dict(species="marmoset", item="trials with missing engaged label",
                       value=int(pd.isna(df.engaged).sum())))
    df["engaged"] = df.engaged.astype(bool)

    # compare engagement labels with the standalone engagement file
    e2 = pd.read_csv(ENGAGE_CSV).rename(columns={"name": "animal"})
    m = units.merge(e2[["animal", "stage", "session_datetime", "engaged"]],
                    on=["animal", "stage", "session_datetime"],
                    how="left", suffixes=("", "_file"))
    checks.append(dict(species="marmoset", item="engaged label disagreements vs file",
                       value=int((m.engaged.astype(str) != m.engaged_file.astype(str)).sum())))

    df["stage"] = pd.Categorical(df.stage, categories=STAGE_ORDER, ordered=False)
    df["p_success"] = df.stage.astype(str).map(STAGE_PSUCCESS)
    # dv = 2*p_success - 1, same scale as the human dv
    df["dv"] = 2.0 * df.p_success - 1.0
    df["group"] = pd.Categorical(df.group, categories=["WT", "Shank3"])

    checks.append(dict(species="marmoset", item="final trials", value=len(df)))
    checks.append(dict(species="marmoset", item="final sessions",
                       value=df.session.nunique()))
    checks.append(dict(species="marmoset", item="final animals",
                       value=df.animal.nunique()))
    return df


def human_trials(checks: list) -> pd.DataFrame:
    from sbi_for_diffusion_models.load_human import derive_stage_cat

    units = pd.read_csv(HUMAN_UNITS)
    units["subject"] = units.subject.astype(str)
    checks.append(dict(species="human", item="fitted subjects", value=len(units)))

    df = pd.read_csv(HUMAN_CSV, compression="infer", low_memory=False)
    df = df[df.specie == "Human"].copy()
    df["name"] = df.name.astype(str)
    checks.append(dict(species="human", item="raw human trials", value=len(df)))
    df = df[df.name.isin(set(units.subject))].copy()
    checks.append(dict(species="human", item="trials of fitted subjects", value=len(df)))

    out = []
    for _, g in df.groupby("name", sort=False):
        g = g.sort_values("trial", kind="mergesort",
                          na_position="last").reset_index(drop=True)
        if "stage_cat" not in g.columns or g["stage_cat"].isna().all():
            g["stage_cat"] = derive_stage_cat(g)
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    checks.append(dict(species="human", item="training trials dropped",
                       value=int((df.stage_cat == "training").sum())))
    df = df[df.stage_cat == "test"].copy()

    n0 = len(df)
    df = df[df.outcome != "omission"].copy()
    checks.append(dict(species="human", item="omissions dropped", value=n0 - len(df)))
    n0 = len(df)
    df = df.dropna(subset=["rt", "choice", "correct_side",
                           "flashes_left", "flashes_right"]).copy()
    checks.append(dict(species="human", item="incomplete trials dropped",
                       value=n0 - len(df)))

    df["correct"] = (df.choice == df.correct_side).astype(int)
    df["rt"] = df.rt.astype(float)
    n0 = len(df)
    df = df[np.isfinite(df.rt) & (df.rt > 0)].copy()
    checks.append(dict(species="human", item="trials dropped (rt<=0/nonfinite)",
                       value=n0 - len(df)))
    df["log_rt"] = np.log(df.rt)
    df["chose_right"] = (df.choice == "right").astype(int)

    # per-trial difficulty dv = |pR - pL|; p_nominal only defined when pL + pR = 1
    pl = df.probflashleft.astype(float)
    pr = df.probflashright.astype(float)
    df["dv"] = (pr - pl).abs()
    df["p_nominal"] = np.where((pl + pr - 1.0).abs() < 1e-6,
                               np.maximum(pl, pr), np.nan)
    df["complementary"] = ((pl + pr - 1.0).abs() < 1e-6).astype(int)
    checks.append(dict(species="human", item="trials with complementary pL+pR=1",
                       value=int(df.complementary.sum())))
    checks.append(dict(species="human", item="subjects with any non-complementary trial",
                       value=int(df.loc[df.complementary == 0, "name"].nunique())))
    checks.append(dict(species="human", item="trials with missing dv",
                       value=int(df.dv.isna().sum())))

    df["subject"] = df.name
    df["group"] = pd.Categorical(df.name.map(dict(zip(units.subject, units.group))),
                                 categories=["TD", "ASD", "PMS"])
    checks.append(dict(species="human", item="final trials", value=len(df)))
    checks.append(dict(species="human", item="final subjects",
                       value=df.subject.nunique()))
    for g, n in df.groupby("group", observed=True).subject.nunique().items():
        checks.append(dict(species="human", item=f"subjects in {g}", value=int(n)))
    checks.append(dict(species="human", item="within-subject SD of dv (median)",
                       value=float(df.groupby("subject").dv.std().median())))
    checks.append(dict(species="human", item="within-subject SD of dv (min)",
                       value=float(df.groupby("subject").dv.std().min())))
    checks.append(dict(species="human", item="distinct dv per subject (median)",
                       value=float(df.groupby("subject").dv.nunique().median())))
    return df


def reconcile(marm: pd.DataFrame, hum: pd.DataFrame, checks: list) -> None:
    """Compare per-unit n_trials / accuracy / mean_rt against the older unit tables."""
    for name, df, ukey, old in [
        ("marmoset", marm, "session", OLD_MARM_UNITS),
        ("human", hum, "subject", OLD_HUMAN_UNITS),
    ]:
        if not os.path.exists(old):
            continue
        o = pd.read_csv(old).set_index("unit")
        mine = df.groupby(ukey).agg(n_trials=("correct", "size"),
                                    accuracy=("correct", "mean"),
                                    mean_rt=("rt", "mean"))
        j = mine.join(o[["n_trials", "accuracy", "mean_rt"]], rsuffix="_old",
                      how="inner")
        checks.append(dict(species=name, item="units matched to old table",
                           value=len(j)))
        for c in ["n_trials", "accuracy", "mean_rt"]:
            checks.append(dict(species=name, item=f"max |{c} - {c}_old|",
                               value=float((j[c] - j[f"{c}_old"]).abs().max())))


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    checks: list = []
    marm = marmoset_trials(checks)
    hum = human_trials(checks)
    reconcile(marm, hum, checks)

    mcols = ["animal", "group", "stage", "p_success", "session", "session_datetime",
             "engaged", "sex", "trial", "correct", "rt", "log_rt", "chose_right",
             "dv", "evid"]
    hcols = ["subject", "group", "trial", "correct", "rt", "log_rt", "chose_right",
             "dv", "p_nominal", "complementary"]
    marm[mcols].to_csv(f"{OUTDIR}/trials_marmoset.csv.gz", index=False)
    hum[hcols].to_csv(f"{OUTDIR}/trials_human.csv.gz", index=False)

    ck = pd.DataFrame(checks)
    ck.to_csv(f"{OUTDIR}/cohort_check.csv", index=False)
    print(ck.to_string(index=False))


if __name__ == "__main__":
    main()
