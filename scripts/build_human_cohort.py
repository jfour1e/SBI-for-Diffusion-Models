#!/usr/bin/env python
"""Build the human cohort CSV: the FINAL human subjects plus PMS subject GEO1242.

The added subject's flash strings were stored as numbers ("10011.0"); they are
zero-padded back to `flash_bins` and checked against numflashleft/numflashright.
Group is set to PMS.

Run:  .venv/bin/python scripts/build_human_cohort.py
Out:  human_cohort_112.csv  (+ human_cohort_112.provenance.json)
"""
from __future__ import annotations

import hashlib
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL = os.path.join(ROOT, "ALLspecies_trials_FINAL.csv")
NEW = os.path.join(ROOT, "new_subjects_6PMS (1).csv")
OUT = os.path.join(ROOT, "human_cohort_112.csv")

ADD_GEOID = "GEO1242"
ADD_GROUP = "PMS"

EXPECT_BASE = {"ASD": 71, "TD": 33, "PMS": 7}
EXPECT_FINAL_COUNTS = {"ASD": 71, "TD": 33, "PMS": 8}

STR_COLS = {"flashes_left": str, "flashes_right": str}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _repair_one(s: str, nb: int, n_expected: int, col: str) -> str:
    """Zero-pad one mangled flash string back to `nb` bins, checked against popcount."""
    if s.endswith(".0"):
        s = s[:-2]
    padded = s.zfill(nb)
    if set(padded) - {"0", "1"}:
        raise SystemExit(f"{col}: non-binary flash string {s!r} (bins={nb})")
    if len(padded) != nb:
        raise SystemExit(
            f"{col}={s!r} has {len(padded)} digits but flash_bins={nb}; interior "
            "digits were lost, this is NOT recoverable by zero-padding"
        )
    if padded.count("1") != n_expected:
        raise SystemExit(
            f"{col}: checksum failed -- {padded!r} has {padded.count('1')} flashes, "
            f"but the count column says {n_expected}"
        )
    return padded


def repair_flashes(df: pd.DataFrame) -> pd.DataFrame:
    """Restore zero-padded flash strings, asserting the popcount checksum."""
    out = df.copy()
    left, right = [], []
    n_repaired = n_skipped = 0
    for _, r in out.iterrows():
        nb, l0, r0 = r["flash_bins"], r["flashes_left"], r["flashes_right"]
        if pd.isna(nb) or pd.isna(l0) or pd.isna(r0):
            # load_human drops these rows outright; carry them through untouched.
            left.append(l0)
            right.append(r0)
            n_skipped += 1
            continue
        nb = int(nb)
        lz = _repair_one(str(l0), nb, int(r["numflashleft"]), "flashes_left")
        rz = _repair_one(str(r0), nb, int(r["numflashright"]), "flashes_right")
        if lz != str(l0) or rz != str(r0):
            n_repaired += 1
        left.append(lz)
        right.append(rz)
    out["flashes_left"] = left
    out["flashes_right"] = right
    print(f"  repaired {n_repaired}/{len(out)} trials "
          f"({n_skipped} skipped as NaN); all popcount checksums passed")
    return out


def main() -> None:
    print(f"Reading {FINAL} ...")
    chunks = []
    for c in pd.read_csv(FINAL, dtype=STR_COLS, chunksize=2_000_000, low_memory=False):
        chunks.append(c[c["specie"] == "Human"])
    base = pd.concat(chunks, ignore_index=True)
    counts = base.groupby("group")["name"].nunique().to_dict()
    print(f"  {len(base)} human rows, {base['name'].nunique()} subjects, {counts}")
    if counts != EXPECT_BASE:
        raise SystemExit(f"FINAL human cohort is {counts}, expected {EXPECT_BASE}")

    print(f"Reading {NEW} ...")
    new = pd.read_csv(NEW, dtype=STR_COLS)
    add = new[new["geoID"] == ADD_GEOID].copy()
    if add.empty:
        raise SystemExit(f"{ADD_GEOID} not found in {NEW}")
    if add["name"].nunique() != 1:
        raise SystemExit(f"{ADD_GEOID} spans {add['name'].nunique()} name blocks; "
                         "the loader keys on `name`, so this needs a rule")
    subject = add["name"].iloc[0]
    print(f"  {ADD_GEOID} -> name={subject!r}, {len(add)} rows, "
          f"group column says {add['group'].unique().tolist()} (forcing {ADD_GROUP})")
    if subject in set(base["name"]):
        raise SystemExit(f"{subject} is already in FINAL; refusing to duplicate")

    add = repair_flashes(add)
    add["group"] = ADD_GROUP
    add["passes_our_acc_trial_QC"] = True
    add = add[base.columns]

    out = pd.concat([base, add], ignore_index=True)
    final_counts = out.groupby("group")["name"].nunique().to_dict()
    print(f"Merged: {len(out)} rows, {out['name'].nunique()} subjects, {final_counts}")
    if final_counts != EXPECT_FINAL_COUNTS:
        raise SystemExit(f"cohort is {final_counts}, expected {EXPECT_FINAL_COUNTS}")

    out.to_csv(OUT, index=False)
    prov = {
        "built": pd.Timestamp.now().isoformat(),
        "output": os.path.basename(OUT),
        "output_sha256": sha256(OUT),
        "n_rows": int(len(out)),
        "n_subjects": int(out["name"].nunique()),
        "per_group_n": final_counts,
        "sources": [
            {"path": FINAL, "sha256": sha256(FINAL),
             "bytes": os.path.getsize(FINAL), "contributed": "111 subjects"},
            {"path": NEW, "sha256": sha256(NEW), "bytes": os.path.getsize(NEW),
             "contributed": f"{ADD_GEOID} ({subject}), flash strings repaired, group forced to PMS"},
        ],
    }
    with open(OUT.replace(".csv", ".provenance.json"), "w") as f:
        json.dump(prov, f, indent=2)
    print(f"Wrote {OUT}")
    print(f"Wrote {OUT.replace('.csv', '.provenance.json')}")


if __name__ == "__main__":
    main()
