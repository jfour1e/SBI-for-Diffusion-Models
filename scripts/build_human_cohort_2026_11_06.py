#!/usr/bin/env python
"""Build the human cohort from `human_trials_2026-11-06.csv`.

Inclusion: >= 10 correct 90:10 training trials and >= 70 scored (non-omission) test trials,
pooled over a person's sessions. `name` stays the file's person key; `session_id` is the
source session and `stage_cat` comes from `is_test`, which is what `load_human_sessions` reads.

Run:  .venv/bin/python scripts/build_human_cohort_2026_11_06.py
Out:  human_cohort_2026-11-06.csv, human_cohort_2026-11-06_subjects.csv
      (subject, group, group_file, n_trials; `group` merges MERGE_GROUPS)
"""
from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from sbi_for_diffusion_models.load_human import load_human_sessions  # noqa: E402

SRC = os.path.join(ROOT, "human_trials_2026-11-06.csv")
OUT = os.path.join(ROOT, "human_cohort_2026-11-06.csv")
OUT_SUBJECTS = os.path.join(ROOT, "human_cohort_2026-11-06_subjects.csv")

MIN_TRAIN_CORRECT = 10
MIN_TEST_SCORED = 70
MERGE_GROUPS = {"ASD profound": "ASD"}
EXPECT_COUNTS = {"ASD": 63, "ASD profound": 30, "TD": 41, "PMS": 13}


def main() -> None:
    df = pd.read_csv(SRC, dtype={"flashes_left": str, "flashes_right": str}, low_memory=False)
    if set(df["specie"].unique()) != {"Human"}:
        raise SystemExit(f"expected a human-only file, got {df['specie'].unique()}")
    if df.groupby("name")["group"].nunique().gt(1).any():
        raise SystemExit("a person has more than one group label")

    is_9010 = df["probflashleft"].round(2).isin([0.1, 0.9])
    per = pd.DataFrame({
        "group_file": df.groupby("name")["group"].first(),
        "train_correct": (~df["is_test"] & is_9010 & (df["outcome"] == "correct")).groupby(df["name"]).sum(),
        "test_scored": (df["is_test"] & (df["outcome"] != "omission")).groupby(df["name"]).sum(),
    })
    keep = per[(per["train_correct"] >= MIN_TRAIN_CORRECT) & (per["test_scored"] >= MIN_TEST_SCORED)]
    counts = keep["group_file"].value_counts().to_dict()
    print(f"{len(per)} people in file, {len(keep)} meet the criteria {counts}")
    if counts != EXPECT_COUNTS:
        raise SystemExit(f"cohort is {counts}, expected {EXPECT_COUNTS}")

    out = df[df["name"].isin(keep.index)].copy()
    out["session_id"] = out["source_session"]
    out["stage_cat"] = out["is_test"].map({True: "test", False: "training"})
    out.to_csv(OUT, index=False)

    rows = []
    for subj, r in keep.sort_index().iterrows():
        _, meta = load_human_sessions(OUT, subject=subj, autoregressive=True)
        rows.append({"subject": subj, "group": MERGE_GROUPS.get(r["group_file"], r["group_file"]),
                     "group_file": r["group_file"], "n_trials": meta[0]["n_trials"]})
    subjects = pd.DataFrame(rows)
    subjects.to_csv(OUT_SUBJECTS, index=False)
    print(subjects["group"].value_counts().to_dict(), "n_trials", subjects["n_trials"].describe()[["min", "50%", "max"]].to_dict())
    print(f"wrote {OUT} and {OUT_SUBJECTS}")


if __name__ == "__main__":
    main()
