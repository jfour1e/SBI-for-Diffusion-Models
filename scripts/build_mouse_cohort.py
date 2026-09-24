#!/usr/bin/env python
"""Build the QC-filtered mouse cohort file from ALLspecies_trials_FINAL.csv.

Keeps mice with passes_our_acc_trial_QC == True and adds stage_cat from the
numeric stage (3 -> "100-0", 4 -> "90-10", 5 -> "80-20").

Run:  .venv/bin/python scripts/build_mouse_cohort.py
Out:  mouse_cohort_62.csv  (+ mouse_cohort_62.provenance.json)
"""
from __future__ import annotations

import hashlib
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL = os.path.join(ROOT, "ALLspecies_trials_FINAL.csv")
OUT = os.path.join(ROOT, "mouse_cohort_62.csv")

STAGE_MAP = {"3": "100-0", "4": "90-10", "5": "80-20"}
EXPECT_N_MICE = 62
EXPECT_GROUPS = {"WT": 29, "SHANK3-HET": 14, "SHANK3-HOM": 19}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    print(f"Reading {FINAL} ...")
    chunks = []
    for c in pd.read_csv(FINAL, dtype={"flashes_left": str, "flashes_right": str},
                         chunksize=2_000_000, low_memory=False):
        chunks.append(c[c["specie"] == "Mouse"])
    df = pd.concat(chunks, ignore_index=True)
    print(f"  {len(df)} mouse rows, {df['name'].nunique()} animals")

    qc = df["passes_our_acc_trial_QC"].astype(bool)
    per_mouse = qc.groupby(df["name"]).mean()
    mixed = per_mouse[(per_mouse > 0) & (per_mouse < 1)]
    if len(mixed):
        raise SystemExit(
            "QC flag is not all-or-nothing per mouse for: "
            f"{sorted(mixed.index)} -- the cohort rule assumed it was"
        )
    keep = set(per_mouse[per_mouse == 1].index)
    dropped = sorted(set(per_mouse.index) - keep)
    print(f"  QC: keeping {len(keep)} mice, dropping {len(dropped)}: {dropped}")

    df = df[qc & df["name"].isin(keep)].copy()

    df["stage"] = df["stage"].astype(str).str.strip()
    unknown = sorted(set(df["stage"]) - set(STAGE_MAP))
    if unknown:
        raise SystemExit(f"unmapped mouse stage values: {unknown}")
    df["stage_cat"] = df["stage"].map(STAGE_MAP)

    n_mice = df["name"].nunique()
    counts = df.groupby("group")["name"].nunique().to_dict()
    print(f"  final: {len(df)} rows, {n_mice} mice, {counts}")
    print(f"  per stage_cat: {df['stage_cat'].value_counts().to_dict()}")
    if n_mice != EXPECT_N_MICE:
        raise SystemExit(f"expected {EXPECT_N_MICE} mice, got {n_mice}")
    if counts != EXPECT_GROUPS:
        raise SystemExit(f"expected groups {EXPECT_GROUPS}, got {counts}")

    df.to_csv(OUT, index=False)
    prov = {
        "built": pd.Timestamp.now().isoformat(),
        "output": os.path.basename(OUT),
        "output_sha256": sha256(OUT),
        "n_rows": int(len(df)),
        "n_mice": int(n_mice),
        "per_group_n": counts,
        "dropped_mice": dropped,
        "rule": "passes_our_acc_trial_QC == True (all-or-nothing per mouse)",
        "stage_map": STAGE_MAP,
        "source": {"path": FINAL, "sha256": sha256(FINAL),
                   "bytes": os.path.getsize(FINAL)},
    }
    with open(OUT.replace(".csv", ".provenance.json"), "w") as f:
        json.dump(prov, f, indent=2)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
