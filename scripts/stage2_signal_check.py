"""Compare unpooled stage-1 Cohen's d with standardised stage-2 contrasts, per parameter.

Outputs: stage2_signal_check.csv in OUTDIR.
Usage:   PYTHONPATH=src .venv/bin/python scripts/stage2_signal_check.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUTDIR = os.environ.get("OUTDIR", "hierarchical/behaviour_vs_params")
PARAMS = ["a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"]


def main() -> None:
    import arviz as az
    os.makedirs(OUTDIR, exist_ok=True)
    rows = []

    # --- human: two-level, one contrast per non-reference group ------------------------
    f = pd.read_csv("group_outputs_humans_v2ann/group_pairwise_tests.csv")
    h = pd.read_csv("hierarchical/human_v2ann_student_t/group_mean_contrasts.csv")
    for grp in ("ASD", "PMS"):
        fs = f[(f.group_a == "TD") & (f.group_b == grp)].set_index("param")
        hs = h[h.group == grp].set_index("param")
        for p in PARAMS:
            rows.append(dict(species="human", stage="ALL", group=grp, param=p,
                             unpooled_d=float(fs.loc[p, "cohens_d"]),
                             unpooled_p=float(fs.loc[p, "t_p"]),
                             pooled_std=float(hs.loc[p, "std_median"]),
                             pooled_excludes_zero=bool(hs.loc[p, "excludes_zero"])))

    # --- marmoset: per stage, animal level -------------------------------------------
    f = pd.read_csv("group_outputs_marmoset_v2ann2_cohortA/per_stage_group_tests.csv")
    ps = pd.read_csv("hierarchical/marmoset_v2ann2_student_t/per_stage_contrasts.csv")
    t = az.from_netcdf("hierarchical/marmoset_v2ann2_student_t/trace.nc")
    sb = t.posterior["sigma_between"].values.reshape(-1, 2, len(PARAMS))
    sb_ref = np.median(sb[:, 0, :], axis=0)          # WT is index 0
    for stage in f.stage.unique():
        fs = f[f.stage == stage].set_index("param")
        hs = ps[ps.stage == stage].set_index("param")
        for p in PARAMS:
            if p not in fs.index or p not in hs.index:
                continue
            rows.append(dict(species="marmoset", stage=stage, group="Shank3", param=p,
                             unpooled_d=float(fs.loc[p, "cohens_d"]),
                             unpooled_p=float(fs.loc[p, "t_p"]),
                             pooled_std=float(hs.loc[p, "median"]) / sb_ref[PARAMS.index(p)],
                             pooled_excludes_zero=bool(hs.loc[p, "excludes_zero"])))

    df = pd.DataFrame(rows)
    df["sign_agrees"] = np.sign(df.unpooled_d) == np.sign(df.pooled_std)
    df["ratio_pooled_over_unpooled"] = df.pooled_std / df.unpooled_d
    df.to_csv(os.path.join(OUTDIR, "stage2_signal_check.csv"), index=False)
    for sp, g in df.groupby("species"):
        ok = g.dropna(subset=["unpooled_d", "pooled_std"])
        r = np.corrcoef(ok.unpooled_d, ok.pooled_std)[0, 1]
        big = ok[np.abs(ok.unpooled_d) > 0.05]
        print(f"{sp}: n={len(ok)}  corr(unpooled d, pooled std) = {r:.3f}  "
              f"sign agreement {ok.sign_agrees.mean():.1%}  "
              f"median |pooled|/|unpooled| = "
              f"{np.median(np.abs(big.pooled_std) / np.abs(big.unpooled_d)):.2f}")
        lost = ok[(ok.unpooled_p < 0.05) & (~ok.pooled_excludes_zero)]
        gained = ok[(ok.unpooled_p >= 0.05) & (ok.pooled_excludes_zero)]
        print(f"    significant unpooled but not pooled: {len(lost)} "
              f"{list(zip(lost.stage, lost.param))}")
        print(f"    significant pooled but not unpooled: {len(gained)} "
              f"{list(zip(gained.stage, gained.param))}")
    print(f"wrote {OUTDIR}/stage2_signal_check.csv")


if __name__ == "__main__":
    main()
