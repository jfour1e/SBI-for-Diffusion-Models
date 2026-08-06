#!/usr/bin/env python
"""Convert per-subject *_OGformat.csv exports into the ALLspecies combined schema.

The human NPE fit pipeline (scripts/fit_all_humans.py -> load_human_sessions)
reads the wide combined CSV, keyed by:
    specie, name, group, stage_cat, outcome, rt, choice, correct_side,
    flashes_left, flashes_right, trial

New subjects sometimes arrive only in the raw "OGformat" per-subject export
(username, subID, choice[0/1], reactiontime, reward, flashes_*, correct_side[0/1],
probflash*). This script maps one or more OGformat files into combined rows so
they can be dropped straight into the existing loader.

Mapping decisions (mirroring the existing combined data):
  * name      = username (the combined CSV keys humans by the hash, not GEO ID)
  * choice    1 -> "right", 0 -> "left", blank -> omission (dropped downstream)
  * correct_side 1 -> "right", 0 -> "left"
  * outcome   omission if no response, else correct/error from choice==correct_side
  * stage_cat leading contiguous block of 90/10 orientation trials -> "training",
              everything after the first non-90/10 difficulty -> "test"
              (matches the "first 10-15 orientation trials" note in load_human.py)

Usage:
    python scripts/ogformat_to_combined.py OUT.csv IN1_OGformat.csv [IN2 ...]
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd

COMBINED_COLS = [
    "name", "specie", "group", "stage", "sex",
    "session_datetime", "trial_datetime", "trial",
    "choice", "outcome", "rt", "correct_side",
    "flashes_left", "flashes_right", "numflashleft", "numflashright",
    "probflashleft", "probflashright", "flash_bins", "init_time", "stage_cat",
]

_SIDE = {1: "right", 0: "left", 1.0: "right", 0.0: "left"}


def _is_9010(pl: float, pr: float) -> bool:
    """True if this trial is a 90/10 orientation difficulty."""
    vals = sorted([round(float(pl), 3), round(float(pr), 3)])
    return vals == [0.1, 0.9]


def convert_one(path: str) -> pd.DataFrame:
    src = pd.read_csv(path, dtype={"flashes_left": str, "flashes_right": str},
                      low_memory=False)
    src = src.sort_values("trial").reset_index(drop=True)

    # stage_cat: leading contiguous run of 90/10 trials is orientation/training.
    stage_cat = []
    in_training = True
    for _, r in src.iterrows():
        if in_training and _is_9010(r["probflashleft"], r["probflashright"]):
            stage_cat.append("training")
        else:
            in_training = False
            stage_cat.append("test")

    out = pd.DataFrame(index=src.index, columns=COMBINED_COLS)
    out["name"] = src["username"]
    out["specie"] = "Human"
    out["group"] = src["group"]
    out["stage"] = np.nan
    out["sex"] = src.get("Sex", np.nan)
    out["session_datetime"] = np.nan
    out["trial_datetime"] = np.nan
    out["trial"] = src["trial"].astype(float)

    choice_num = pd.to_numeric(src["choice"], errors="coerce")
    cs_num = pd.to_numeric(src["correct_side"], errors="coerce")
    out["choice"] = choice_num.map(_SIDE)
    out["correct_side"] = cs_num.map(_SIDE)

    is_omission = choice_num.isna()
    correct = (choice_num == cs_num)
    out["outcome"] = np.where(is_omission, "omission",
                              np.where(correct, "correct", "error"))

    out["rt"] = pd.to_numeric(src["reactiontime"], errors="coerce")
    out["flashes_left"] = src["flashes_left"]
    out["flashes_right"] = src["flashes_right"]
    out["numflashleft"] = src.get("numflashleft", np.nan)
    out["numflashright"] = src.get("numflashright", np.nan)
    out["probflashleft"] = src["probflashleft"]
    out["probflashright"] = src["probflashright"]
    out["flash_bins"] = np.nan
    out["init_time"] = np.nan
    out["stage_cat"] = stage_cat

    n_test = (out["stage_cat"] == "test").sum()
    n_omit = int(is_omission.sum())
    sid = src["subID"].iloc[0] if "subID" in src else "?"
    print(f"  {path}: {sid} ({src['username'].iloc[0]}) "
          f"rows={len(out)} training={len(out) - n_test} test={n_test} "
          f"omissions={n_omit}")
    return out


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out_path, in_paths = sys.argv[1], sys.argv[2:]
    frames = [convert_one(p) for p in in_paths]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(out_path, index=False)
    print(f"Wrote {len(combined)} rows for {len(frames)} subject(s) -> {out_path}")


if __name__ == "__main__":
    main()
