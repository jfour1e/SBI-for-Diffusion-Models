"""Build `human_geoid_crosswalk.csv`: task username -> GEO id (+ task visit).

Sources, in priority order:
  1. `geode_trials_final (1).csv`  (username, geoid, visit, group)
  2. `new_subjects_6PMS (1).csv`   (geoID, name)
  3. `GEO*_<username>_OGformat.csv`(subID, username)
  4. `geoid_crosswalk_manual.csv`  (geoid, name[, visit]), if present

Usage: .venv/bin/python scripts/build_geoid_crosswalk.py
"""
from __future__ import annotations

import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "human_geoid_crosswalk.csv")
COHORT = os.environ.get("COHORT_CSV", os.path.join(ROOT, "human_cohort_112.csv"))
TRIALS = os.environ.get("GEODE_TRIALS", os.path.join(ROOT, "geode_trials_final (1).csv"))


def main() -> None:
    parts = []

    if os.path.exists(TRIALS):
        t = pd.read_csv(TRIALS, usecols=["username", "geoid", "visit", "group"], low_memory=False)
        d = (t.dropna(subset=["username", "geoid"])
               .groupby("username", as_index=False)
               .agg(geoid=("geoid", "first"), task_visit=("visit", "first"),
                    group_trials=("group", "first"), n_trial_rows=("geoid", "size")))
        multi = t.dropna(subset=["username", "geoid"]).groupby("username").geoid.nunique()
        if (multi > 1).any():
            raise SystemExit(f"{os.path.basename(TRIALS)}: username maps to >1 GEO id: "
                             f"{multi[multi > 1].to_dict()}")
        parts.append(d.rename(columns={"username": "name"}).assign(source=os.path.basename(TRIALS)))

    p = os.path.join(ROOT, "new_subjects_6PMS (1).csv")
    if os.path.exists(p):
        d = pd.read_csv(p, usecols=["geoID", "name"], low_memory=False).drop_duplicates()
        parts.append(d.rename(columns={"geoID": "geoid"}).assign(source=os.path.basename(p)))
    for p in sorted(glob.glob(os.path.join(ROOT, "*_OGformat.csv"))):
        d = pd.read_csv(p, usecols=["subID", "username"], low_memory=False).drop_duplicates()
        parts.append(d.rename(columns={"subID": "geoid", "username": "name"})
                     .assign(source=os.path.basename(p)))
    p = os.path.join(ROOT, "geoid_crosswalk_manual.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        parts.append(d.assign(source=d.get("source", "geoid_crosswalk_manual.csv")))

    xw = pd.concat(parts, ignore_index=True).dropna(subset=["geoid", "name"])
    xw["geoid"] = xw.geoid.astype(str).str.strip().str.upper()
    xw["name"] = xw.name.astype(str).str.strip()
    # keep the highest-priority row per username
    xw = xw.drop_duplicates("name", keep="first").sort_values(["geoid", "name"])

    conflict = (pd.concat(parts, ignore_index=True).dropna(subset=["geoid", "name"])
                  .assign(geoid=lambda d: d.geoid.astype(str).str.strip().str.upper())
                  .groupby("name").geoid.nunique())
    if (conflict > 1).any():
        raise SystemExit(f"username maps to >1 GEO id across sources: {conflict[conflict > 1].to_dict()}")

    cohort = set(pd.read_csv(COHORT, usecols=["name"]).name.unique())
    xw["in_cohort"] = xw.name.isin(cohort)
    cols = ["geoid", "name", "task_visit", "group_trials", "n_trial_rows", "in_cohort", "source"]
    xw = xw.reindex(columns=cols)
    xw.to_csv(OUT, index=False)

    linked = xw[xw.in_cohort]
    print(f"wrote {OUT}: {len(xw)} (geoid, name) pairs, {xw.geoid.nunique()} GEO ids")
    print(f"cohort subjects linked: {linked.name.nunique()} / {len(cohort)}")
    print("  by source:\n" + linked.source.value_counts().to_string())
    unlinked = sorted(cohort - set(xw.name))
    print(f"unlinked cohort subjects ({len(unlinked)}): {unlinked}")


if __name__ == "__main__":
    main()
