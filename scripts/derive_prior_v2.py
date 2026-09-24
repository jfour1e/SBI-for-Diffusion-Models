#!/usr/bin/env python
"""Derive data-calibrated ("v2") per-session NPE priors for human and marmoset.

Maps stage-1 per-unit fits into the unconstrained space of the v1 prior and
writes a per-parameter (loc, scale) table plus diagnostics to prior_v2/.

Run:  .venv/bin/python scripts/derive_prior_v2.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from sbi_for_diffusion_models.hierarchical.transforms import (
    to_unconstrained,
    unconstrained_prior,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "prior_v2")

PARAMS = ("a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err")

SOURCES = {
    "human": dict(
        csv=os.path.join(ROOT, "group_outputs_humans_final", "all_subjects.csv"),
        model_name="lapse_noleak_ar_human",
        expect_rows=111,
    ),
    "marmoset": dict(
        csv=os.path.join(ROOT, "group_outputs_ar_120k_anylen", "all_animals_all_stages.csv"),
        model_name="lapse_noleak_ar",
        expect_rows=287,
    ),
    # QC-filtered mouse cohort
    "mouse": dict(
        csv=os.path.join(ROOT, "group_outputs_mice", "all_mice_all_stages_FILTERED.csv"),
        model_name="lapse_noleak_ar_mouse",
        expect_rows=186,
    ),
}

# scale = max of the terms in `derive_scale`
POP_SD_MULT = 1.5    # prior SD >= POP_SD_MULT x between-unit SD
RANGE_Q = 99.0       # RANGE_Q-th percentile of |z - loc| within RANGE_Z prior SDs
RANGE_Z = 2.0
NARROW_CAP = 2.0     # max narrowing factor vs the v1 scale
WEAK_RATIO = 0.25    # median posterior/prior variance ratio above which a param is "weak"
DESHRINK_Z = 2.0
MAX_Z = 2.5          # max |z - loc| of any unit, in prior SDs
MIN_SCALE = 0.05


def sd_to_unconstrained(theta: np.ndarray, sd: np.ndarray, kinds) -> np.ndarray:
    """Map a natural-space posterior SD to unconstrained space.

    sd_z = (T^-1(theta+sd) - T^-1(theta-sd)) / 2, with the interval clipped to the support.
    """
    theta = np.asarray(theta, float)
    sd = np.asarray(sd, float)
    lo = np.empty_like(theta)
    hi = np.empty_like(theta)
    for d, kind in enumerate(kinds):
        t, s = theta[:, d], sd[:, d]
        if kind == "sigmoid":
            lo[:, d] = np.clip(t - s, 1e-6, 1 - 1e-6)
            hi[:, d] = np.clip(t + s, 1e-6, 1 - 1e-6)
        elif kind == "exp":
            lo[:, d] = np.clip(t - s, 1e-6, None)
            hi[:, d] = t + s
        else:
            lo[:, d] = t - s
            hi[:, d] = t + s
    return 0.5 * (to_unconstrained(hi, kinds) - to_unconstrained(lo, kinds))


def delta_sd_to_unconstrained(theta: np.ndarray, sd: np.ndarray, kinds) -> np.ndarray:
    """Plain delta-method |dz/dtheta| * sd, for comparison."""
    theta = np.asarray(theta, float)
    out = np.empty_like(theta)
    for d, kind in enumerate(kinds):
        t = theta[:, d]
        if kind == "sigmoid":
            out[:, d] = sd[:, d] / np.clip(t * (1 - t), 1e-12, None)
        elif kind == "exp":
            out[:, d] = sd[:, d] / np.clip(t, 1e-12, None)
        else:
            out[:, d] = sd[:, d]
    return out


def constrained_summary(loc: float, scale: float, kind: str) -> tuple[float, float, float]:
    """(median, 2.5th, 97.5th) of the prior marginal in natural units."""
    z = np.array([loc, loc - 1.959964 * scale, loc + 1.959964 * scale])[:, None]
    from sbi_for_diffusion_models.hierarchical.transforms import to_constrained
    t = to_constrained(z, (kind,))[:, 0]
    return float(t[0]), float(t[1]), float(t[2])


def deshrink(z: np.ndarray, s: np.ndarray, mu0: float, s0: float):
    """Gaussian prior division per unit: 1/t^2 = 1/s^2 - 1/s0^2, zL = t^2 (z/s^2 - mu0/s0^2).

    Returns (zL, t2, admissible mask), admissible where s < 0.95 * s0.
    """
    adm = s < 0.95 * s0
    inv_t2 = np.where(adm, 1.0 / np.maximum(s, 1e-12) ** 2 - 1.0 / s0 ** 2, np.nan)
    t2 = 1.0 / inv_t2
    zL = t2 * (z / np.maximum(s, 1e-12) ** 2 - mu0 / s0 ** 2)
    return zL, t2, adm


def derive_scale(sigma_between, dev_q, dev_max, old_scale, weak, deshrink_gap):
    """Returns (scale, name of the binding term, all terms)."""
    terms = {
        "population": POP_SD_MULT * sigma_between,
        "coverage": dev_q / RANGE_Z,
        "worst_case": dev_max / MAX_Z,
        "narrow_cap": old_scale / NARROW_CAP,
        "floor": MIN_SCALE,
    }
    if weak:
        terms["weak_no_narrow"] = old_scale
        terms["weak_deshrink"] = deshrink_gap / DESHRINK_Z
    which = max(terms, key=terms.get)
    return float(terms[which]), which, terms


def analyse(species: str, spec: dict) -> list[dict]:
    df = pd.read_csv(spec["csv"])
    if len(df) != spec["expect_rows"]:
        raise SystemExit(
            f"{species}: expected {spec['expect_rows']} rows in {spec['csv']}, got {len(df)}"
        )
    prior = unconstrained_prior(spec["model_name"])
    if tuple(prior.param_names) != PARAMS:
        raise SystemExit(f"{species}: param order {prior.param_names} != {PARAMS}")
    kinds = prior.kinds

    theta = df[list(PARAMS)].to_numpy(float)
    sd = df[[f"{p}_sd" for p in PARAMS]].to_numpy(float)

    z = to_unconstrained(theta, kinds)
    sd_z = sd_to_unconstrained(theta, sd, kinds)
    sd_z_delta = delta_sd_to_unconstrained(theta, sd, kinds)

    rows = []
    for d, name in enumerate(PARAMS):
        zi, si = z[:, d], sd_z[:, d]
        old_loc, old_scale = prior.loc[d], prior.scale[d]

        var_fitted = float(np.var(zi, ddof=1))
        noise = float(np.mean(si ** 2))
        sigma_between = float(np.sqrt(max(var_fitted - noise, 0.0)))
        mu = float(np.mean(zi))

        var_ratio = float(np.median(si ** 2 / old_scale ** 2))
        weak = var_ratio > WEAK_RATIO
        zL, t2, adm = deshrink(zi, si, old_loc, old_scale)
        mu_deshrunk = float(np.nanmean(zL[adm])) if adm.sum() > 2 else np.nan
        sig_deshrunk = (
            float(np.sqrt(max(np.var(zL[adm], ddof=1) - np.mean(t2[adm]), 0.0)))
            if adm.sum() > 2 else np.nan
        )

        loc = mu
        dev = np.abs(zi - loc)
        dev_q = float(np.percentile(dev, RANGE_Q))
        gap = abs(mu_deshrunk - loc) if np.isfinite(mu_deshrunk) else 0.0
        scale, binding, terms = derive_scale(
            sigma_between, dev_q, float(dev.max()), old_scale, weak, gap
        )

        worst_i = int(np.argmax(dev))
        med_o, lo_o, hi_o = constrained_summary(old_loc, old_scale, kinds[d])
        med_n, lo_n, hi_n = constrained_summary(loc, scale, kinds[d])

        rows.append(dict(
            species=species, param=name, kind=kinds[d], n=len(zi),
            z_mean=mu, z_min=float(zi.min()), z_max=float(zi.max()),
            sd_fitted=float(np.sqrt(var_fitted)), noise_rms=float(np.sqrt(noise)),
            sigma_between=sigma_between,
            noise_frac=float(noise / var_fitted) if var_fitted > 0 else np.nan,
            var_ratio_med=var_ratio, weak=weak,
            deshrunk_admissible=float(adm.mean()),
            mu_deshrunk=mu_deshrunk, sigma_deshrunk=sig_deshrunk,
            delta_vs_central=float(np.median(sd_z_delta[:, d] / np.maximum(si, 1e-12))),
            old_loc=old_loc, old_scale=old_scale, new_loc=loc, new_scale=scale,
            binding=binding,
            term_population=terms["population"], term_coverage=terms["coverage"],
            term_narrow_cap=terms["narrow_cap"],
            offset_old_sd=float((mu - old_loc) / old_scale),
            ratio_old=float(np.sqrt(var_fitted) / old_scale),
            worst_unit_z_old=float(np.max(np.abs(zi - old_loc)) / old_scale),
            worst_unit_z_new=float(dev.max() / scale),
            p99_unit_z_new=float(dev_q / scale),
            worst_unit=str(df.iloc[worst_i, 0]),
            worst_unit_natural=float(theta[worst_i, d]),
            old_median=med_o, old_lo95=lo_o, old_hi95=hi_o,
            new_median=med_n, new_lo95=lo_n, new_hi95=hi_n,
            nat_min=float(theta[:, d].min()), nat_max=float(theta[:, d].max()),
        ))
    return rows


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    all_rows = []
    for sp, spec in SOURCES.items():
        all_rows += analyse(sp, spec)
    out = pd.DataFrame(all_rows)
    out.to_csv(os.path.join(OUTDIR, "prior_v2_derivation.csv"), index=False)

    pd.set_option("display.width", 250, "display.max_columns", 60)
    for sp in SOURCES:
        s = out[out.species == sp]
        print(f"\n===== {sp.upper()}  (n={s.n.iloc[0]}) =====")
        print(s[[
            "param", "kind", "z_mean", "sd_fitted", "noise_rms", "sigma_between",
            "noise_frac", "var_ratio_med", "old_loc", "old_scale", "new_loc",
            "new_scale", "binding", "offset_old_sd", "ratio_old",
            "worst_unit_z_old", "worst_unit_z_new",
        ]].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
        print("\n  constrained-space medians / 95% intervals, observed natural range")
        print(s[[
            "param", "old_median", "old_lo95", "old_hi95",
            "new_median", "new_lo95", "new_hi95", "nat_min", "nat_max",
        ]].to_string(index=False, float_format=lambda v: f"{v:9.4f}"))

    spec = {}
    for sp in SOURCES:
        s = out[out.species == sp]
        # scales rounded up
        spec[sp] = {r.param: [round(r.new_loc, 4),
                              float(np.ceil(r.new_scale * 1e4) / 1e4)]
                    for r in s.itertuples()}
    with open(os.path.join(OUTDIR, "prior_v2_spec.json"), "w") as f:
        json.dump(spec, f, indent=2)
    print("\nPRIOR_SPEC_V2 =", json.dumps(spec, indent=2))
    print(f"\nWrote {OUTDIR}/prior_v2_derivation.csv and prior_v2_spec.json")


if __name__ == "__main__":
    main()
