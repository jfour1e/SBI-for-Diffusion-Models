#!/usr/bin/env python
"""Null-effect check: how often a cohort simulated with zero group contrasts gets a credible one.

Reads posterior_local.npz written by cohort_npe_eval.py (STEPS=local, EVAL_NAME=null) on cohorts
simulated from a PHI_FILE whose non-reference group means equal the reference group's.

Env:
  NULL_DIR   eval output dir (default cohort_npe_runs/ens_mousew4/null)
  LEVELS     comma-separated two-sided credibility levels (default 0.90,0.95,0.99)
"""
import json
import os

import numpy as np
import pandas as pd

PARAMS = ["a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"]


def main():
    null_dir = os.environ.get("NULL_DIR", "cohort_npe_runs/ens_mousew4/null")
    levels = [float(c) for c in os.environ.get("LEVELS", "0.90,0.95,0.99").split(",")]
    d = np.load(os.path.join(null_dir, "posterior_local.npz"), allow_pickle=True)
    post, phi, groups = d["post"], d["phi"], [str(g) for g in d["groups"]]
    D = len(PARAMS)
    true = np.stack([phi[:, g * D:(g + 1) * D] - phi[:, :D] for g in range(1, len(groups))], 1)
    if np.abs(true).max() > 1e-6:
        raise SystemExit("phi has nonzero contrasts; not a null corpus")

    rows, flags = [], {lv: [] for lv in levels}
    for gi, g in enumerate(groups[1:], start=1):
        c = post[:, :, gi * D:(gi + 1) * D] - post[:, :, :D]
        p_gt0 = (c > 0).mean(0)
        for j, p in enumerate(PARAMS):
            row = {"contrast": f"{g}-{groups[0]}", "param": p,
                   "post_mean_sd": float(c[:, :, j].mean(0).std()), "post_sd_med": float(np.median(c[:, :, j].std(0)))}
            for lv in levels:
                a = (1 - lv) / 2
                hit = (p_gt0[:, j] < a) | (p_gt0[:, j] > 1 - a)
                row[f"fp_{lv:g}"] = float(hit.mean())
                if p != "p_lapse":
                    flags[lv].append(hit)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(null_dir, "null_false_positives.csv"), index=False)

    k = post.shape[1]
    family = {f"{lv:g}": {"any_non_lapse": float(np.any(flags[lv], 0).mean()),
                          "expected_per_contrast": 1 - lv} for lv in levels}
    with open(os.path.join(null_dir, "null_summary.json"), "w") as f:
        json.dump({"n_cohorts": k, "groups": groups, "familywise": family}, f, indent=1)

    pd.set_option("display.width", 200)
    print(f"{k} null cohorts; false-positive rate per contrast (expected 1 - level)\n{df.round(3).to_string(index=False)}")
    print(f"\ncohorts with any non-lapse contrast credible: {json.dumps(family, indent=1)}")


if __name__ == "__main__":
    main()
