"""Studentised max-T correction for the marmoset per-stage permutation tests.

Each stage's t is divided by its permutation-null SD before taking the max.
Reads marmoset_perm_null_draws.csv.gz and marmoset_perm_per_stage.csv.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/behaviour_mixed_perm_studentized.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUT = os.environ.get("OUTDIR", "hierarchical/behaviour_mixed_models")
STAGES = ["100-0", "90-10", "80-20", "70-30", "60-40", "randomProb"]


def main() -> None:
    nd = pd.read_csv(f"{OUT}/marmoset_perm_null_draws.csv.gz")
    if list(nd.columns[:6]) == STAGES:          # older layout: 6 RT, 6 dup, 6 acc_*
        rt = nd.iloc[:, 0:6].to_numpy(float)
        acc = nd[[f"acc_{s}" for s in STAGES]].to_numpy(float)
    else:
        rt = nd[[f"rt_{s}" for s in STAGES]].to_numpy(float)
        acc = nd[[f"acc_{s}" for s in STAGES]].to_numpy(float)

    obs = pd.read_csv(f"{OUT}/marmoset_perm_per_stage.csv")
    rows = []
    for label, null in [("log RT", rt), ("accuracy (logit)", acc)]:
        o = obs[obs.outcome == label].set_index("stage").loc[STAGES]
        sd = null.std(axis=0, ddof=1)
        stud_null = null / sd
        maxabs = np.abs(stud_null).max(axis=1)
        for k, stg in enumerate(STAGES):
            t_obs = float(o.t.iloc[k])
            s_obs = t_obs / sd[k]
            rows.append(dict(
                outcome=label, stage=stg,
                estimate=float(o.estimate.iloc[k]), se=float(o.se.iloc[k]),
                t_model=t_obs, null_sd_of_t=float(sd[k]),
                t_studentised=s_obs,
                p_perm_uncorrected=float(o.p_perm_uncorrected.iloc[k]),
                p_perm_maxT_studentised=(1 + int((maxabs >= abs(s_obs)).sum()))
                                        / (1 + len(maxabs)),
                n_perm=int(o.n_perm.iloc[k])))
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/marmoset_perm_per_stage_studentised.csv", index=False)
    pd.set_option("display.width", 220)
    print(d.to_string(index=False))
    print("\nNote: null_sd_of_t far from 1 means the model's asymptotic SE at that stage "
          "is mis-calibrated;\n>1 means the asymptotic test is anti-conservative there.")


if __name__ == "__main__":
    main()
