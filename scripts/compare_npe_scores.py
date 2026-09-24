#!/usr/bin/env python
"""Compare two `score.json` files written by scripts/score_npe_checkpoint.py.

    .venv/bin/python scripts/compare_npe_scores.py \
        score_outputs/baseline_marmoset/score.json \
        score_outputs/finetuned_marmoset/score.json

Direction of "better":
  R^2            higher
  RMSE/prior SD  lower
  mean sq z      closer to 1 (>1 over-confident, <1 under-confident)
  SBC            fewer parameters rejecting rank uniformity
"""
from __future__ import annotations

import argparse
import json

import pandas as pd


def load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    args = ap.parse_args()

    a, b = load(args.baseline), load(args.candidate)

    keys = ["model_name", "n_datasets", "post_samples", "seed", "num_trials",
            "P", "species", "p_success_train_values"]
    mismatch = {k: (a.get(k), b.get(k)) for k in keys if a.get(k) != b.get(k)}
    print(f"baseline : {a['checkpoint']}  [{a.get('label') or '-'}]")
    print(f"candidate: {b['checkpoint']}  [{b.get('label') or '-'}]")
    if mismatch:
        print("\n!! NOT APPLES-TO-APPLES -- these settings differ:")
        for k, (va, vb) in mismatch.items():
            print(f"   {k}: {va}  vs  {vb}")
    else:
        print("settings match (same model, N, S, seed, task) -> directly comparable")

    print("\n--- SBC (chi-square rejections at alpha=0.05, out of "
          f"{len(a['param_names'])} params) ---")
    for name in a["sbc"]:
        ra = a["sbc"][name]["summary"]["n_reject_chi2"]
        rb = b["sbc"].get(name, {}).get("summary", {}).get("n_reject_chi2", "n/a")
        print(f"  {name:>16}: {ra}  ->  {rb}")
    for name in a["sbc"]:
        ra = a["sbc"][name]["summary"].get("n_reject_chi2_bonferroni", "n/a")
        rb = b["sbc"].get(name, {}).get("summary", {}).get("n_reject_chi2_bonferroni", "n/a")
        print(f"  {name + ' (Bonf)':>16}: {ra}  ->  {rb}")
    print(f"  {'verdict':>16}: {a['sbc_verdict']}  ->  {b['sbc_verdict']}")
    print(f"  {'power check':>16}: {'OK' if a['sbc_power_check_ok'] else 'WEAK'}"
          f"  ->  {'OK' if b['sbc_power_check_ok'] else 'WEAK'}")

    print("\n--- per-parameter SBC chi2 p-value (actual posterior) ---")
    rows = []
    for p in a["param_names"]:
        rows.append(dict(param=p,
                         base_chi2_p=a["sbc"]["actual"]["per_param"][p]["chi2_p"],
                         cand_chi2_p=b["sbc"]["actual"]["per_param"][p]["chi2_p"]))
    print(pd.DataFrame(rows).to_string(index=False,
                                       float_format=lambda v: f"{v:.3g}"))

    print("\n--- recovery ---")
    rows = []
    for p in a["param_names"]:
        ra, rb = a["recovery"][p], b["recovery"][p]
        rows.append(dict(
            param=p,
            R2_base=ra["r2"], R2_cand=rb["r2"], dR2=rb["r2"] - ra["r2"],
            rmseSD_base=ra["rmse_over_prior_sd"], rmseSD_cand=rb["rmse_over_prior_sd"],
            d_rmseSD=rb["rmse_over_prior_sd"] - ra["rmse_over_prior_sd"],
            z2_base=ra["mean_sq_z"], z2_cand=rb["mean_sq_z"],
        ))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nmean dR2      : {df.dR2.mean():+.4f}   (positive = candidate better)")
    print(f"mean d RMSE/SD: {df.d_rmseSD.mean():+.4f}   (negative = candidate better)")
    print(f"mean |z2-1|   : {abs(df.z2_base - 1).mean():.3f} -> "
          f"{abs(df.z2_cand - 1).mean():.3f}   (lower = better calibrated)")


if __name__ == "__main__":
    main()
