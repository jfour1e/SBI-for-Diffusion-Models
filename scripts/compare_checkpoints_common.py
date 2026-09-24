#!/usr/bin/env python
"""Score several NPE checkpoints on one common test set simulated from stage-1 fitted theta.

Reports raw RMSE, R^2, bias and mean squared z-score per parameter, plus pairwise
% error reduction relative to the first model.

Usage
-----
  .venv/bin/python scripts/compare_checkpoints_common.py --preset marmoset_v1_v2
  .venv/bin/python scripts/compare_checkpoints_common.py --preset human_v1_v2

  # explicit, any number of checkpoints (first --model is the reference)
  .venv/bin/python scripts/compare_checkpoints_common.py \
      --species marmoset \
      --model v1:lapse_noleak_ar:models/npe_lapse_noleak_ar_mixed_100_090_080_070_060.pt \
      --model v2:lapse_noleak_ar_v2:models_v2/npe_lapse_noleak_ar_v2_mixed_100_090_080_070_060.pt \
      --post-samples 400 --seed 7 --outdir common_test_outputs/marmoset_v1_v2

  # re-run with theta perturbed by its fitted posterior SD
  ... --jitter-reps 3
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from typing import Sequence

import numpy as np
import pandas as pd
import torch

torch.distributions.Distribution.set_default_validate_args(False)

from sbi_for_diffusion_models.common_test import (
    PRESETS,
    REAL_THETA_CLUSTER_COL,
    REAL_THETA_ROW_UNIT,
    REAL_THETA_SOURCES,
    ModelUnderTest,
    cluster_bootstrap,
    jitter_theta,
    load_real_theta,
    pairwise_reduction,
    pct_error_reduction,
    score_models_on_common_theta,
)
from sbi_for_diffusion_models.model_specs import select_model
from sbi_for_diffusion_models.run_config import PULSE_INTERVAL, SPECIES, T_MAX


# ---- printing ----

def _matrix(per_model: dict, labels: Sequence[str], params: Sequence[str],
            metric: str) -> pd.DataFrame:
    cols = {}
    for lab in labels:
        rec = per_model[lab]["recovery"].set_index("param")
        cols[lab] = [float(rec.loc[p, metric]) for p in params]
    return pd.DataFrame(cols, index=list(params))


def _print_matrix(title: str, df: pd.DataFrame, *, note: str = "",
                  fmt: str = "{:.4f}", mean_row: bool = True) -> None:
    show = df.copy()
    if mean_row:
        show.loc["MEAN"] = df.mean(axis=0)
    print(f"\n--- {title} ---" + (f"   ({note})" if note else ""))
    print(show.to_string(float_format=lambda v: fmt.format(v)))


def _print_reduction(labels: Sequence[str], params: Sequence[str],
                     rmse: dict[str, dict[str, float]]) -> None:
    ref = labels[0]
    cols = {}
    for lab in labels[1:]:
        cols[f"{lab} vs {ref}"] = [
            pct_error_reduction(rmse[ref][p], rmse[lab][p]) for p in params
        ]
    df = pd.DataFrame(cols, index=list(params))
    _print_matrix("% RAW-RMSE reduction (positive = better than the reference)",
                  df, note=f"reference = {ref}", fmt="{:+.0f}%")


def _resolve_models(args, ap) -> tuple[str, list[ModelUnderTest]]:
    if args.preset:
        species, triples = PRESETS[args.preset]
        if args.species and args.species != species:
            ap.error(f"--preset {args.preset} is {species}, not {args.species}")
        return species, [ModelUnderTest(*t) for t in triples]
    if not args.species:
        ap.error("--species is required (or use --preset)")
    if len(args.model) < 2:
        ap.error("need at least two --model LABEL:MODEL_NAME:CHECKPOINT entries")
    return args.species, [ModelUnderTest.parse(s) for s in args.model]


def _run_once(models, theta, *, args, verbose=True) -> dict:
    return score_models_on_common_theta(
        models, theta,
        post_samples=args.post_samples,
        seed=args.seed,
        device=args.device,
        post_batch=args.post_batch,
        verbose=verbose,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS),
                    help="canonical comparison (fills in --species and --model)")
    ap.add_argument("--species", choices=sorted(REAL_THETA_SOURCES),
                    help="which real-theta table to use as the common test set")
    ap.add_argument("--model", action="append", default=[],
                    metavar="LABEL:MODEL_NAME:CHECKPOINT",
                    help="repeatable; the FIRST one is the comparison reference")
    ap.add_argument("--theta-csv", default=None,
                    help="override the real-theta CSV for --species")
    ap.add_argument("--cluster-col", default=None,
                    help="column identifying the independent unit for the "
                         "bootstrap (default: animal / subject by species)")
    ap.add_argument("--post-samples", type=int, default=400)
    ap.add_argument("--post-batch", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="subsample the real-theta table to this many rows (0 = all)")
    ap.add_argument("--bootstrap-reps", type=int, default=2000,
                    help="cluster-bootstrap reps for the CI on %% reduction (0 = off)")
    ap.add_argument("--jitter-reps", type=int, default=0,
                    help="re-run with theta perturbed by its fitted posterior SD")
    ap.add_argument("--jitter-scale", type=float, default=1.0)
    ap.add_argument("--device", default=os.environ.get("DEVICE", "cpu"))
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    species, models = _resolve_models(args, ap)
    labels = [m.label for m in models]
    theta_csv = args.theta_csv or REAL_THETA_SOURCES[species]
    cluster_col = args.cluster_col or REAL_THETA_CLUSTER_COL.get(species)
    outdir = args.outdir or os.path.join(
        "common_test_outputs", args.preset or f"{species}_" + "_".join(labels))

    param_names = tuple(select_model(models[0].model_name)[2])
    real = load_real_theta(theta_csv, param_names, cluster_col=cluster_col,
                           max_rows=(args.max_rows or None), row_seed=args.seed)

    print("=" * 78)
    print("Common-test-set checkpoint comparison (RAW RMSE, no prior normaliser)")
    print(f"  species        : {species}")
    print(f"  real theta     : {real.source}")
    print(f"  row unit       : {REAL_THETA_ROW_UNIT.get(species, 'row')}")
    print(f"  test sessions  : {real.n}"
          + (f"  ({real.n_clusters} clusters by '{real.cluster_col}')"
             if real.cluster is not None else "")
          + (f"  [{real.n_dropped_nan} rows dropped for NaN]" if real.n_dropped_nan else ""))
    if real.n_clipped:
        print(f"  !! {real.n_clipped} theta entries clipped into the prior support")
    print(f"  params         : {list(param_names)}")
    print(f"  env            : SPECIES={SPECIES} T_MAX={T_MAX} PULSE_INTERVAL={PULSE_INTERVAL}")
    for m in models:
        print(f"  model [{m.label}] : {m.model_name}  <- {m.checkpoint}")
    print(f"  post samples   : {args.post_samples}   seed: {args.seed}   device: {args.device}")
    print(f"  outdir         : {os.path.abspath(outdir)}")
    print("=" * 78, flush=True)

    res = _run_once(models, real.theta, args=args)
    sig = res["signature"]
    per_model = res["per_model"]
    print(f"\nshared task signature: T={sig.num_trials} trials/session, P={sig.P}, "
          f"ar={sig.autoregressive}, pulses={sig.pulse_generator}, "
          f"p_R={sig.p_success_per_trial}, p_success={list(sig.p_success_values)}")
    print("(identical for every checkpoint -- otherwise this run would have been refused)")

    params = list(param_names)
    _print_matrix("R^2 (higher better; same test set, so it ranks exactly as RAW RMSE)",
                  _matrix(per_model, labels, params, "r2"), fmt="{:.3f}")
    _print_matrix("RAW RMSE (lower better) -- the headline number",
                  _matrix(per_model, labels, params, "rmse"), fmt="{:.4f}")
    _print_matrix("bias = mean(posterior mean - truth)",
                  _matrix(per_model, labels, params, "bias"), fmt="{:+.4f}")
    _print_matrix("mean squared z-score (want ~1; >1 over-confident)",
                  _matrix(per_model, labels, params, "mean_sq_z"), fmt="{:.2f}")

    rmse = {lab: {p: float(per_model[lab]["recovery"].set_index("param").loc[p, "rmse"])
                  for p in params} for lab in labels}
    _print_reduction(labels, params, rmse)

    boot = None
    if args.bootstrap_reps and len(labels) >= 2:
        boot = cluster_bootstrap(
            real.theta, per_model[labels[0]]["post_mean"], per_model[labels[1]]["post_mean"],
            params, cluster=real.cluster, reps=args.bootstrap_reps, seed=args.seed,
        )
        print(f"\n--- % reduction {labels[1]} vs {labels[0]}: bootstrap over "
              f"{int(boot.n_clusters.iloc[0])} clusters "
              f"('{real.cluster_col or 'row'}'), {args.bootstrap_reps} reps ---")
        print(boot.drop(columns=["n_clusters"]).to_string(
            index=False, float_format=lambda v: f"{v:.3g}"))
        print("(CI is uncertainty about the COHORT, not the simulation)")

    jitter = None
    if args.jitter_reps:
        if real.theta_sd is None:
            raise SystemExit(
                f"--jitter-reps needs '<param>_sd' columns in {theta_csv}; none usable")
        print(f"\n{'=' * 78}\nJITTER CHECK: theta perturbed by "
              f"{args.jitter_scale:g} x its own fitted posterior SD, {args.jitter_reps} reps"
              f"\n{'=' * 78}", flush=True)
        jitter = []
        for rep in range(int(args.jitter_reps)):
            th_j = jitter_theta(real.theta, real.theta_sd, params,
                                seed=args.seed + 1000 * (rep + 1), scale=args.jitter_scale)
            print(f"\n[jitter rep {rep + 1}/{args.jitter_reps}]", flush=True)
            rj = _run_once(models, th_j, args=args, verbose=True)
            rec = {lab: rj["per_model"][lab]["recovery"].set_index("param")
                   for lab in labels}
            row = {"rep": rep + 1}
            for p in params:
                for lab in labels[1:]:
                    row[f"{p}:{lab}"] = pct_error_reduction(
                        float(rec[labels[0]].loc[p, "rmse"]), float(rec[lab].loc[p, "rmse"]))
            jitter.append(row)
        jdf = pd.DataFrame(jitter)
        base = pd.Series({f"{p}:{lab}": pct_error_reduction(rmse[labels[0]][p], rmse[lab][p])
                          for p in params for lab in labels[1:]})
        summary = pd.DataFrame(dict(
            unjittered=base,
            jitter_mean=jdf.drop(columns=["rep"]).mean(),
            jitter_min=jdf.drop(columns=["rep"]).min(),
            jitter_max=jdf.drop(columns=["rep"]).max(),
        ))
        print("\n--- % RAW-RMSE reduction: unjittered vs jittered reps ---")
        print(summary.to_string(float_format=lambda v: f"{v:+.0f}"))
        flips = [k for k in summary.index
                 if np.sign(summary.loc[k, "unjittered"]) != np.sign(summary.loc[k, "jitter_min"])
                 or np.sign(summary.loc[k, "unjittered"]) != np.sign(summary.loc[k, "jitter_max"])]
        print(f"\nsign of the reduction flips under jitter for: {flips or 'nothing'}")

    os.makedirs(outdir, exist_ok=True)
    out = dict(
        species=species,
        theta_csv=real.source,
        row_unit=REAL_THETA_ROW_UNIT.get(species),
        n_test_sessions=real.n,
        n_clusters=real.n_clusters,
        cluster_col=real.cluster_col,
        n_dropped_nan=real.n_dropped_nan,
        n_theta_clipped=real.n_clipped,
        param_names=list(param_names),
        env=dict(SPECIES=SPECIES, T_MAX=float(T_MAX), PULSE_INTERVAL=float(PULSE_INTERVAL)),
        seed=int(args.seed), post_samples=int(args.post_samples), device=args.device,
        signature={f.name: getattr(sig, f.name) for f in dataclasses.fields(sig)},
        models={lab: dict(
            model_name=per_model[lab]["model"].model_name,
            checkpoint=os.path.abspath(per_model[lab]["model"].checkpoint),
            prior_version=per_model[lab]["prior_version"],
            recovery={r.param: {k: v for k, v in r._asdict().items()
                                if k not in ("Index", "param")}
                      for r in per_model[lab]["recovery"].itertuples()},
        ) for lab in labels},
        reference=labels[0],
        pct_error_reduction=pairwise_reduction(rmse, params),
        bootstrap=(None if boot is None else
                   {r.param: dict(pct_reduction=r.pct_reduction, ci_lo=r.ci_lo,
                                  ci_hi=r.ci_hi,
                                  frac_reps_positive=r.frac_reps_positive)
                    for r in boot.itertuples()}),
        jitter=(None if jitter is None else
                dict(reps=int(args.jitter_reps), scale=float(args.jitter_scale),
                     per_rep=jitter)),
    )
    json_path = os.path.join(outdir, "common_test_comparison.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2, default=float)
    np.save(os.path.join(outdir, "theta_common.npy"), real.theta)
    for lab in labels:
        np.save(os.path.join(outdir, f"post_mean_{lab}.npy"), per_model[lab]["post_mean"])
    long = pd.concat([per_model[lab]["recovery"].assign(label=lab) for lab in labels])
    long.to_csv(os.path.join(outdir, "recovery_long.csv"), index=False)

    print("\n" + "=" * 78)
    for lab in labels:
        rec = per_model[lab]["recovery"]
        print(f"{lab:>10}: mean R^2 {rec.r2.mean():.3f}   mean |z2-1| "
              f"{(rec.mean_sq_z - 1).abs().mean():.2f}   "
              f"prior {per_model[lab]['prior_version']}")
    print(f"JSON: {json_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
