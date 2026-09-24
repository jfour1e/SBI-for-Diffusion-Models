#!/usr/bin/env python
"""Build the human cohort from `geode_trials_clean2_filtered_allspecies_format.csv`.

A visit (username) qualifies if accuracy >= ACC_PCT% (omissions count as wrong) and it
has >= MIN_TRIALS trials. A GEO id is included if it has >= 1 qualifying visit, and its
qualifying visits are pooled into one subject. The file's `passed_QC` column is ignored.

Output: `name` is the GEO id, `username` the task username, `session_id` the visit.

Run:  .venv/bin/python scripts/build_human_cohort_geode.py
Out:  human_cohort_geode_171.csv  (+ human_cohort_geode_171.provenance.json)
"""
from __future__ import annotations

import hashlib
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "geode_trials_clean2_filtered_allspecies_format.csv")
OUT = os.path.join(ROOT, "human_cohort_geode_171.csv")

ACC_PCT = 62
MIN_TRIALS = 150
DISSIMILAR = 0.10

EXPECT_COUNTS = {"ASD": 107, "TD": 51, "PMS": 9, "FMR1": 2, "16p": 2}

STR_COLS = {"flashes_left": str, "flashes_right": str}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    print(f"Reading {SRC} ...")
    df = pd.read_csv(SRC, dtype=STR_COLS, low_memory=False)
    if set(df["specie"].unique()) != {"Human"}:
        raise SystemExit(f"expected a human-only file, got {df['specie'].unique()}")

    visits = (df.assign(correct=df["outcome"] == "correct")
                .groupby("name")
                .agg(geoID=("geoID", "first"), group=("group", "first"),
                     n_trials=("trial", "size"), n_correct=("correct", "sum"),
                     accuracy=("correct", "mean"),
                     session_datetime=("session_datetime", "min"))
                .reset_index())
    if df.groupby("name")["geoID"].nunique().gt(1).any():
        raise SystemExit("a username maps to more than one GEO id")
    # integer comparison so accuracy exactly at ACC_PCT qualifies
    visits["qualifies"] = ((visits["n_correct"] * 100 >= ACC_PCT * visits["n_trials"])
                           & (visits["n_trials"] >= MIN_TRIALS))
    keep = visits[visits["qualifies"]]

    groups = keep.groupby("geoID")["group"].nunique()
    if groups.gt(1).any():
        raise SystemExit(f"GEO ids with conflicting group labels: {groups[groups > 1].index.tolist()}")

    per_person = keep.groupby("geoID").agg(
        group=("group", "first"), n_visits=("name", "size"),
        accuracies=("accuracy", lambda a: [round(v, 4) for v in a]),
        spread=("accuracy", lambda a: float(a.max() - a.min())),
    )
    counts = per_person["group"].value_counts().to_dict()
    print(f"  {len(visits)} visits, {visits['geoID'].nunique()} people in file")
    print(f"  {len(keep)} qualifying visits -> {len(per_person)} people {counts}")
    if counts != EXPECT_COUNTS:
        raise SystemExit(f"cohort is {counts}, expected {EXPECT_COUNTS}")

    out = df[df["name"].isin(keep["name"])].copy()
    out["username"] = out["name"]
    out["session_id"] = out["name"]
    out["name"] = out["geoID"]
    out = out.drop(columns=["passed_QC"])
    out.to_csv(OUT, index=False)

    pooled = per_person[per_person["n_visits"] > 1]
    prov = {
        "built": pd.Timestamp.now().isoformat(),
        "output": os.path.basename(OUT),
        "output_sha256": sha256(OUT),
        "source": {"path": SRC, "sha256": sha256(SRC), "bytes": os.path.getsize(SRC)},
        "rule": {"visit_accuracy_ge_pct": ACC_PCT, "visit_min_trials": MIN_TRIALS,
                 "accuracy_denominator": "all trials, omissions counted wrong",
                 "multi_visit": "pool all qualifying visits",
                 "passed_QC_column": "ignored"},
        "n_rows": int(len(out)),
        "n_subjects": int(len(per_person)),
        "per_group_n": counts,
        "n_pooled_people": int(len(pooled)),
        "pooled_dissimilar_gt_10pt": {
            g: r["accuracies"] for g, r in pooled[pooled["spread"] > DISSIMILAR].iterrows()
        },
        "visits_dropped": visits.loc[~visits["qualifies"], ["name", "geoID", "group", "n_trials", "accuracy"]]
                                .round(4).to_dict(orient="records"),
    }
    with open(OUT.replace(".csv", ".provenance.json"), "w") as f:
        json.dump(prov, f, indent=2)
    print(f"Wrote {OUT}\nWrote {OUT.replace('.csv', '.provenance.json')}")


if __name__ == "__main__":
    main()
