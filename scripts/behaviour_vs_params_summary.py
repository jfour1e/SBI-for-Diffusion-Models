"""Join observed behavioural group tests, PPC group deltas and derived parameter
contrasts into one table (headline_summary.csv).

Usage: PYTHONPATH=src .venv/bin/python scripts/behaviour_vs_params_summary.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

IN = OUT = os.environ.get("OUTDIR", "hierarchical/behaviour_vs_params")
# Which parameter-space contrast a behavioural statistic is expected to load on.
DRIVER = {"accuracy": "log(v*B)", "mean_rt": "log(B/v)", "mean_log_rt": "log(B/v)",
          "sd_rt": "log(B/v)", "p_right": "a0", "bias_mag": "a0"}


def main() -> None:
    obs = pd.read_csv(os.path.join(IN, "behaviour_group_tests.csv"))
    ppc = pd.concat([pd.read_csv(os.path.join(IN, f"ppc_group_delta_{s}.csv"))
                     for s in ("human", "marmoset")], ignore_index=True)
    der = pd.read_csv(os.path.join(IN, "derived_contrasts.csv"))

    obs = obs[obs.level == "subject"].copy()
    ppc = ppc[ppc.level == "subject"].copy()
    for d in (obs, ppc):
        d["stage"] = d.stage.fillna("ALL")
    der["stage"] = der.stage.replace({"MARGINAL": "ALL"})

    m = obs.merge(
        ppc[["species", "stage", "group", "statistic", "ppc_delta_median",
             "ppc_delta_lo95", "ppc_delta_hi95", "obs_ref_level", "ppc_ref_level"]],
        on=["species", "stage", "group", "statistic"], how="left",
        suffixes=("", "_ppc"))
    m["driver"] = m.statistic.map(DRIVER)
    dd = der.rename(columns={"quantity": "driver", "median": "driver_median",
                             "lo95": "driver_lo95", "hi95": "driver_hi95",
                             "p_direction": "driver_p_direction",
                             "excludes_zero": "driver_excludes_zero"})
    m = m.merge(dd[["species", "stage", "group", "driver", "driver_median", "driver_lo95",
                    "driver_hi95", "driver_p_direction", "driver_excludes_zero"]],
                on=["species", "stage", "group", "driver"], how="left")

    trial = pd.read_csv(os.path.join(IN, "behaviour_group_tests.csv"))
    trial = trial[trial.level == "trial"].copy()
    trial["stage"] = trial.stage.fillna("ALL")
    m = m.merge(trial[["species", "stage", "group", "statistic", "delta", "p"]]
                .rename(columns={"delta": "trial_delta", "p": "trial_p"}),
                on=["species", "stage", "group", "statistic"], how="left")

    cols = ["species", "stage", "group", "statistic", "n_ref", "n_grp",
            "trial_delta", "trial_p", "delta", "se", "p", "d",
            "ppc_delta_median", "ppc_delta_lo95", "ppc_delta_hi95",
            "obs_ref_level", "ppc_ref_level",
            "driver", "driver_median", "driver_lo95", "driver_hi95",
            "driver_p_direction", "driver_excludes_zero"]
    m = m[cols].rename(columns={"delta": "unit_delta", "se": "unit_se", "p": "unit_p",
                                "d": "unit_cohens_d"})
    m["ppc_reproduces_obs"] = (m.ppc_delta_lo95 <= m.unit_delta) & (m.unit_delta <= m.ppc_delta_hi95)
    m["ppc_obs_ratio"] = m.ppc_delta_median / m.unit_delta
    m["trial_to_unit_p_ratio"] = np.log10(m.unit_p / m.trial_p)
    m.to_csv(os.path.join(OUT, "headline_summary.csv"), index=False)
    print(f"wrote {OUT}/headline_summary.csv  ({len(m)} rows)")
    with pd.option_context("display.width", 300, "display.max_rows", 300):
        print(m[m.statistic.isin(["accuracy", "mean_log_rt"])][
            ["species", "stage", "group", "statistic", "trial_p", "unit_delta", "unit_p",
             "ppc_delta_median", "ppc_delta_lo95", "ppc_delta_hi95",
             "driver", "driver_median", "driver_p_direction"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
