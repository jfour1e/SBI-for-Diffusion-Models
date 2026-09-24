"""Minimum detectable group contrasts (MDE_95 = 1.96 * posterior SD, MDE_80 = 2.80 * SD)
and a measurement-error vs between/within-subject variance decomposition, per parameter.

Outputs: contrast_power.csv in OUTDIR.
Usage:   PYTHONPATH=src .venv/bin/python scripts/contrast_power.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUTDIR = os.environ.get("OUTDIR", "hierarchical/behaviour_vs_params")
FITS = {"human": "hierarchical/human_v2ann_student_t",
        "marmoset": "hierarchical/marmoset_v2ann2_student_t"}
PARAMS = ["a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"]
KINDS = {"a0": "sigmoid", "v": "exp", "B": "exp", "tau": "sigmoid",
         "p_lapse": "sigmoid", "w_corr": "identity", "w_err": "identity"}
# Common-test recovery R^2 (v2 networks).
RECOVERY_R2 = {
    "marmoset": dict(a0=0.987, v=0.891, B=0.971, tau=0.895, p_lapse=0.778,
                     w_corr=0.946, w_err=0.781),
    "human": dict(a0=0.778, v=0.919, B=0.978, tau=0.968, p_lapse=-0.240,
                  w_corr=0.866, w_err=0.877),
}


def _natural_effect(kind: str, ref_level_z: float, delta: float) -> float:
    """Translate an unconstrained-space effect into a natural-units change."""
    if kind == "exp":
        return float(np.exp(delta))                      # fold change
    if kind == "sigmoid":
        s = lambda z: 1.0 / (1.0 + np.exp(-z))
        return float(s(ref_level_z + delta) - s(ref_level_z))
    return float(delta)


def main() -> None:
    import arviz as az
    os.makedirs(OUTDIR, exist_ok=True)
    rows = []
    for species, fit in FITS.items():
        t = az.from_netcdf(os.path.join(fit, "trace.nc"))
        post = t.posterior
        man = pd.read_json(os.path.join(fit, "manifest.json"), typ="series")
        labels = list(man["group_labels"])
        ref = man["reference_group"]
        ri = labels.index(ref)
        mu = post["mu_group"].values.reshape(-1, len(labels), len(PARAMS))
        sb = post["sigma_between"].values.reshape(-1, len(labels), len(PARAMS))
        sw = (post["sigma_within"].values.reshape(-1, len(labels), len(PARAMS))
              if "sigma_within" in post else None)
        u = pd.read_csv(os.path.join(fit, "stage1_units.csv"))
        subj_col = "animal" if "animal" in u.columns else "subject"
        n_sub = u.groupby("group")[subj_col].nunique().to_dict()
        k_bar = u.groupby(subj_col).size().median() if sw is not None else 1.0
        for gi, g in enumerate(labels):
            if gi == ri:
                continue
            for d, p in enumerate(PARAMS):
                delta = mu[:, gi, d] - mu[:, ri, d]
                sd_post = float(delta.std())
                s_b_ref = float(np.median(sb[:, ri, d]))
                s_b_grp = float(np.median(sb[:, gi, d]))
                s_w_ref = float(np.median(sw[:, ri, d])) if sw is not None else 0.0
                s_w_grp = float(np.median(sw[:, gi, d])) if sw is not None else 0.0
                meas = {}
                for lab, gg in (("ref", ref), ("grp", g)):
                    sub = u[u.group == gg][f"sdt_{p}"].to_numpy(float)
                    meas[lab] = float(np.median(sub[np.isfinite(sub)] ** 2))
                n_r, n_g = n_sub.get(ref, 1), n_sub.get(g, 1)
                v_ref = s_b_ref ** 2 + (s_w_ref ** 2 + meas["ref"]) / k_bar
                v_grp = s_b_grp ** 2 + (s_w_grp ** 2 + meas["grp"]) / k_bar
                se_an = float(np.sqrt(v_ref / n_r + v_grp / n_g))
                se_id = float(np.sqrt((s_b_ref ** 2 + s_w_ref ** 2 / k_bar) / n_r
                                      + (s_b_grp ** 2 + s_w_grp ** 2 / k_bar) / n_g))
                ref_z = float(np.median(mu[:, ri, d]))
                rows.append(dict(
                    species=species, group=g, reference=ref, param=p,
                    kind=KINDS[p], recovery_r2=RECOVERY_R2[species][p],
                    n_subjects_ref=n_r, n_subjects_grp=n_g,
                    sessions_per_subject_median=float(k_bar),
                    observed_contrast=float(np.median(delta)),
                    sd_contrast_posterior=sd_post,
                    mde95=1.96 * sd_post, mde80power=2.80 * sd_post,
                    mde95_in_between_sd=1.96 * sd_post / s_b_ref if s_b_ref > 0 else np.nan,
                    mde95_natural=_natural_effect(KINDS[p], ref_z, 1.96 * sd_post),
                    observed_natural=_natural_effect(KINDS[p], ref_z,
                                                     float(np.median(delta))),
                    sigma_between_ref=s_b_ref, sigma_within_ref=s_w_ref,
                    meas_sd_ref=float(np.sqrt(meas["ref"])),
                    frac_unit_var_measurement=float(
                        (meas["ref"] / k_bar) / v_ref) if v_ref > 0 else np.nan,
                    se_analytic=se_an, se_if_zero_measurement_error=se_id,
                    precision_lost_to_measurement=se_an / se_id if se_id > 0 else np.nan,
                    detectable=bool(abs(np.median(delta)) > 1.96 * sd_post),
                    # (MDE80 / |observed|)^2
                    n_multiplier_for_80pct_power=(
                        float((2.80 * sd_post / abs(np.median(delta))) ** 2)
                        if abs(np.median(delta)) > 1e-9 else np.nan),
                ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTDIR, "contrast_power.csv"), index=False)
    print(f"wrote {OUTDIR}/contrast_power.csv")
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(df[["species", "group", "param", "observed_contrast", "sd_contrast_posterior",
                  "mde95", "mde95_in_between_sd", "frac_unit_var_measurement",
                  "precision_lost_to_measurement", "recovery_r2"]].to_string(index=False))


if __name__ == "__main__":
    main()
