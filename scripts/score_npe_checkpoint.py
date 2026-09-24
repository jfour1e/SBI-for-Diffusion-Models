#!/usr/bin/env python
"""Score an NPE checkpoint on simulated sessions: SBC ranks, an SBC power check
(shrunk/shifted posterior draws), and parameter recovery. Writes <outdir>/score.json.

Simulation settings come from the checkpoint's saved config plus
simulation_overrides_for(model); SPECIES / T_MAX / PULSE_INTERVAL come from the environment.

Usage:
  .venv/bin/python scripts/score_npe_checkpoint.py \
      --checkpoint models/npe_lapse_noleak_ar_mixed_100_090_080_070_060.pt \
      --model-name lapse_noleak_ar \
      --outdir score_outputs/marmoset_baseline \
      --n-datasets 400 --post-samples 500
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch

torch.distributions.Distribution.set_default_validate_args(False)

from sbi.inference.posteriors import DirectPosterior

from sbi_for_diffusion_models import sbc_stats
from sbi_for_diffusion_models.data_simulator import (
    simulate_training_sessions,
    simulate_training_sessions_ar,
    trial_feature_dim,
)
from sbi_for_diffusion_models.mnpe import load_npe
from sbi_for_diffusion_models.model_specs import select_model, simulation_overrides_for
from sbi_for_diffusion_models.models.rt_choice_model import max_num_pulses
from sbi_for_diffusion_models.run_config import PULSE_INTERVAL, SPECIES, T_MAX


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------

@torch.no_grad()
def simulate_datasets(
    *,
    prior_theta,
    simulate_batch_fn,
    autoregressive: bool,
    cfg,
    n_datasets: int,
    num_trials: int,
    P: int,
    device: torch.device,
    seed: int,
    sim_batch: int,
    overrides: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw theta ~ prior and simulate one session each, in chunks of `sim_batch`."""
    session_fn = simulate_training_sessions_ar if autoregressive else simulate_training_sessions
    extra = {}
    if overrides.get("pulse_generator_fn") is not None:
        extra["pulse_generator_fn"] = overrides["pulse_generator_fn"]
    if overrides.get("p_success_per_trial_fn") is not None:
        extra["p_success_per_trial_fn"] = overrides["p_success_per_trial_fn"]

    p_success = tuple(getattr(cfg, "P_SUCCESS_TRAIN_VALUES", (float(cfg.P_SUCCESS),)))

    thetas, xs = [], []
    done = 0
    t0 = time.time()
    while done < n_datasets:
        n = min(int(sim_batch), n_datasets - done)
        theta_b, x_b = session_fn(
            prior_theta,
            num_sessions=n,
            num_trials=int(num_trials),
            simulate_batch_fn=simulate_batch_fn,
            device=device,
            mu_sensory=float(cfg.MU_SENSORY),
            p_success=p_success,
            P=int(P),
            log_rt=bool(cfg.LOG_RT_MANUALLY),
            seed=int(seed) + done,
            warn_on_timeouts=False,
            **extra,
        )
        thetas.append(theta_b.detach().to("cpu", torch.float32))
        xs.append(x_b.detach().to("cpu", torch.float32))
        done += n
        print(f"  [sim] {done}/{n_datasets} sessions ({time.time() - t0:.0f}s)", flush=True)

    return torch.cat(thetas, 0), torch.cat(xs, 0)


@torch.no_grad()
def draw_posterior_samples(
    posterior: DirectPosterior,
    x: torch.Tensor,
    *,
    n_samples: int,
    device: torch.device,
    post_batch: int,
) -> torch.Tensor:
    """(N, S, D) posterior draws on CPU, batched over datasets where possible."""
    out = []
    N = x.shape[0]
    t0 = time.time()
    for s in range(0, N, int(post_batch)):
        e = min(N, s + int(post_batch))
        xb = x[s:e].to(device, torch.float32)
        try:
            # (S, batch, D)
            samp = posterior.sample_batched(
                (int(n_samples),), x=xb, show_progress_bars=False
            )
            samp = samp.permute(1, 0, 2)
        except Exception as exc:  # pragma: no cover - fallback for older sbi
            print(f"  [post] sample_batched unavailable ({exc}); falling back to a loop")
            samp = torch.stack(
                [
                    posterior.sample((int(n_samples),), x=xb[i: i + 1],
                                     show_progress_bars=False)
                    for i in range(xb.shape[0])
                ],
                dim=0,
            )
        out.append(samp.detach().to("cpu", torch.float32))
        print(f"  [post] {e}/{N} datasets sampled ({time.time() - t0:.0f}s)", flush=True)
    return torch.cat(out, 0)


# ---------------------------------------------------------------------------
# SBC
# ---------------------------------------------------------------------------

def ranks_of_truth(theta_true: torch.Tensor, samples: torch.Tensor) -> np.ndarray:
    """rank in {0..S} of each true value among its S posterior draws. Shape (N, D)."""
    return (samples < theta_true[:, None, :]).sum(dim=1).to(torch.int64).numpy()


def rank_table(ranks: np.ndarray, *, n_rank_draws: int, names: Sequence[str],
               n_bins: int) -> pd.DataFrame:
    rows = []
    for d, name in enumerate(names):
        stats = sbc_stats.uniformity(ranks[:, d], n_rank_draws=n_rank_draws, n_bins=n_bins)
        rows.append(dict(scalar=name, site=name, **stats))
    return pd.DataFrame(rows)


def corrupt_shrink(samples: torch.Tensor, rho: float) -> torch.Tensor:
    """Over-confident posterior: shrink draws toward their own mean by factor rho."""
    m = samples.mean(dim=1, keepdim=True)
    return m + float(rho) * (samples - m)


def corrupt_shift(samples: torch.Tensor, delta_sd: float) -> torch.Tensor:
    """Biased posterior: shift draws by delta_sd posterior SDs."""
    sd = samples.std(dim=1, keepdim=True)
    return samples + float(delta_sd) * sd


# ---------------------------------------------------------------------------
# recovery
# ---------------------------------------------------------------------------

def recovery_metrics(theta_true: torch.Tensor, samples: torch.Tensor,
                     *, names: Sequence[str], prior_sd: np.ndarray) -> pd.DataFrame:
    truth = theta_true.numpy()
    mean = samples.mean(dim=1).numpy()
    var = samples.var(dim=1, unbiased=True).numpy()
    sd = np.sqrt(var)

    rows = []
    for d, name in enumerate(names):
        t, m, v = truth[:, d], mean[:, d], var[:, d]
        resid = t - m
        ss_res = float((resid ** 2).sum())
        ss_tot = float(((t - t.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        rmse = float(np.sqrt((resid ** 2).mean()))
        z2 = float((resid ** 2 / np.maximum(v, 1e-30)).mean())
        lo50, hi50 = np.quantile(samples[:, :, d].numpy(), [0.25, 0.75], axis=1)
        lo90, hi90 = np.quantile(samples[:, :, d].numpy(), [0.05, 0.95], axis=1)
        rows.append(dict(
            param=name,
            r2=r2,
            rmse=rmse,
            rmse_over_prior_sd=rmse / float(prior_sd[d]),
            prior_sd=float(prior_sd[d]),
            post_sd_mean=float(sd[:, d].mean()),
            contraction=1.0 - float(sd[:, d].mean()) / float(prior_sd[d]),
            mean_sq_z=z2,
            bias=float(resid.mean()),
            bias_over_prior_sd=float(resid.mean()) / float(prior_sd[d]),
            cover50=float(((t >= lo50) & (t <= hi50)).mean()),
            cover90=float(((t >= lo90) & (t <= hi90)).mean()),
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------

def _fmt(df: pd.DataFrame, cols: dict[str, str]) -> str:
    show = df[list(cols)].rename(columns=cols)
    return show.to_string(index=False, float_format=lambda v: f"{v:.4g}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT"),
                    help="path to the .pt checkpoint to score (any path)")
    ap.add_argument("--model-name", default=os.environ.get("MODEL_NAME"),
                    help="key in model_specs, e.g. lapse_noleak_ar / lapse_noleak_ar_human")
    ap.add_argument("--outdir", default=os.environ.get("OUTDIR", "score_outputs/run"))
    ap.add_argument("--n-datasets", type=int,
                    default=int(os.environ.get("N_DATASETS", "400")))
    ap.add_argument("--post-samples", type=int,
                    default=int(os.environ.get("POST_SAMPLES", "500")))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "1234")))
    ap.add_argument("--n-bins", type=int, default=int(os.environ.get("N_BINS", "20")))
    ap.add_argument("--sim-batch", type=int, default=int(os.environ.get("SIM_BATCH", "128")))
    ap.add_argument("--post-batch", type=int, default=int(os.environ.get("POST_BATCH", "32")))
    ap.add_argument("--shrink", type=float, default=float(os.environ.get("SHRINK", "0.5")),
                    help="power check: shrink posterior draws toward their mean by this factor")
    ap.add_argument("--shift-sd", type=float, default=float(os.environ.get("SHIFT_SD", "0.5")),
                    help="power check: shift posterior draws by this many posterior SDs")
    ap.add_argument("--device", default=os.environ.get("DEVICE", "auto"))
    ap.add_argument("--label", default=os.environ.get("LABEL", ""),
                    help="free-text tag stored in score.json (e.g. 'baseline' / 'finetuned')")
    args = ap.parse_args()

    if not args.checkpoint or not args.model_name:
        ap.error("--checkpoint and --model-name are required (or set CHECKPOINT / MODEL_NAME)")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    sim_fn, prior_theta, param_names, _tag, autoregressive = select_model(args.model_name)
    param_names = list(param_names)
    overrides = simulation_overrides_for(args.model_name)

    if hasattr(prior_theta, "to"):
        prior_theta.to(dev)

    de, saved_cfg = load_npe(args.checkpoint, prior_theta=prior_theta, device=device)
    saved_ar = bool(getattr(saved_cfg, "AUTOREGRESSIVE", False))
    if saved_ar != autoregressive:
        raise RuntimeError(
            f"--model-name {args.model_name!r} implies ar={autoregressive} but the "
            f"checkpoint was trained with AUTOREGRESSIVE={saved_ar}."
        )

    P = max_num_pulses()
    T = int(saved_cfg.NUM_TRIALS_OBS)
    T_override = overrides.get("num_trials_per_session")
    if T_override is not None and int(T_override) != T:
        raise RuntimeError(
            f"model {args.model_name!r} expects {T_override} trials/session but the "
            f"checkpoint was trained with NUM_TRIALS_OBS={T}."
        )
    for attr, live in (("T_MAX", T_MAX), ("PULSE_INTERVAL", PULSE_INTERVAL)):
        saved_val = getattr(saved_cfg, attr, None)
        if saved_val is not None and abs(float(saved_val) - float(live)) > 1e-9:
            raise RuntimeError(
                f"{attr} mismatch: checkpoint={saved_val} but environment={live}. "
                f"Set SPECIES/{attr} to match the checkpoint."
            )

    os.makedirs(args.outdir, exist_ok=True)

    print("=" * 78)
    print("NPE checkpoint scoring")
    print(f"  checkpoint     : {os.path.abspath(args.checkpoint)}")
    print(f"  label          : {args.label or '(none)'}")
    print(f"  model_name     : {args.model_name} (ar={autoregressive})")
    print(f"  params         : {param_names}")
    print(f"  device         : {device}")
    print(f"  SPECIES        : {SPECIES}   T_MAX={T_MAX}  PULSE_INTERVAL={PULSE_INTERVAL}  P={P}")
    print(f"  T (trials/sess): {T}   (from checkpoint config)")
    print(f"  p_success mix  : {getattr(saved_cfg, 'P_SUCCESS_TRAIN_VALUES', None)}")
    print(f"  sim overrides  : {sorted(overrides)}")
    print(f"  n_datasets     : {args.n_datasets}   post_samples: {args.post_samples}")
    print(f"  seed           : {args.seed}   n_bins: {args.n_bins}")
    print(f"  power check    : shrink={args.shrink}  shift={args.shift_sd} post-SD")
    print(f"  outdir         : {os.path.abspath(args.outdir)}")
    print("=" * 78, flush=True)

    posterior = DirectPosterior(posterior_estimator=de, prior=prior_theta, device=device)

    print("\n[1/4] simulating sessions from the prior ...", flush=True)
    theta_true, x = simulate_datasets(
        prior_theta=prior_theta,
        simulate_batch_fn=sim_fn,
        autoregressive=autoregressive,
        cfg=saved_cfg,
        n_datasets=args.n_datasets,
        num_trials=T,
        P=P,
        device=dev,
        seed=args.seed,
        sim_batch=args.sim_batch,
        overrides=overrides,
    )
    expected_x = T * trial_feature_dim(P, ar=autoregressive)
    if x.shape[1] != expected_x:
        raise RuntimeError(f"x dim {x.shape[1]} != expected {expected_x}")

    print("\n[2/4] sampling the posterior ...", flush=True)
    samples = draw_posterior_samples(
        posterior, x, n_samples=args.post_samples, device=dev, post_batch=args.post_batch,
    )
    if samples.shape != (args.n_datasets, args.post_samples, len(param_names)):
        raise RuntimeError(f"unexpected posterior sample shape {tuple(samples.shape)}")

    print("\n[3/4] SBC + power check ...", flush=True)
    S = int(args.post_samples)
    variants = {
        "actual": samples,
        f"shrunk_{args.shrink:g}": corrupt_shrink(samples, args.shrink),
        f"shifted_{args.shift_sd:g}sd": corrupt_shift(samples, args.shift_sd),
    }
    sbc_out: dict[str, dict] = {}
    for vname, vsamp in variants.items():
        r = ranks_of_truth(theta_true, vsamp)
        df = rank_table(r, n_rank_draws=S, names=param_names, n_bins=args.n_bins)
        print(f"\n--- SBC [{vname}] ---")
        print(_fmt(df, {"scalar": "param", "chi2_p": "chi2_p", "ks_p": "ks_p",
                        "mean_rank": "mean_rank", "expected_mean_rank": "exp_mean_rank"}))
        summary = sbc_stats.report(df, vname)
        alpha_bonf = 0.05 / max(1, len(param_names))
        summary["alpha_bonferroni"] = alpha_bonf
        summary["n_reject_chi2_bonferroni"] = int((df.chi2_p < alpha_bonf).sum())
        summary["n_reject_ks_bonferroni"] = int((df.ks_p < alpha_bonf).sum())
        print(f"    Bonferroni (alpha={alpha_bonf:.4f}): "
              f"chi2 {summary['n_reject_chi2_bonferroni']}/{len(param_names)}, "
              f"KS {summary['n_reject_ks_bonferroni']}/{len(param_names)}")
        sbc_out[vname] = dict(
            summary=summary,
            per_param={row.scalar: dict(chi2=row.chi2, chi2_p=row.chi2_p,
                                        ks_stat=row.ks_stat, ks_p=row.ks_p,
                                        mean_rank=row.mean_rank,
                                        expected_mean_rank=row.expected_mean_rank)
                       for row in df.itertuples()},
        )
        np.save(os.path.join(args.outdir, f"ranks_{vname}.npy"), r)
        sbc_stats.plot_ranks(
            r, param_names, os.path.join(args.outdir, f"sbc_ranks_{vname}.png"),
            f"SBC ranks [{vname}] — {os.path.basename(args.checkpoint)}",
            n_rank_draws=S, n_bins=args.n_bins,
        )

    n_par = len(param_names)
    actual_rej = sbc_out["actual"]["summary"]["n_reject_chi2"]
    actual_rej_bonf = sbc_out["actual"]["summary"]["n_reject_chi2_bonferroni"]
    corrupt_rej = {k: v["summary"]["n_reject_chi2"] for k, v in sbc_out.items() if k != "actual"}
    power_ok = all(v >= max(1, n_par // 2) for v in corrupt_rej.values())
    verdict = "PASS" if actual_rej == 0 else "FAIL"
    verdict_bonf = "PASS" if actual_rej_bonf == 0 else "FAIL"

    print("\n[4/4] parameter recovery ...", flush=True)
    prior_draws = torch.as_tensor(prior_theta.sample((100_000,)), dtype=torch.float32).cpu()
    prior_sd = prior_draws.std(dim=0).numpy()
    rec = recovery_metrics(theta_true, samples, names=param_names, prior_sd=prior_sd)
    print(_fmt(rec, {"param": "param", "r2": "R2", "rmse": "RMSE",
                     "rmse_over_prior_sd": "RMSE/priorSD", "mean_sq_z": "mean_z2",
                     "bias_over_prior_sd": "bias/priorSD", "contraction": "contraction",
                     "cover50": "cover50", "cover90": "cover90"}))

    np.save(os.path.join(args.outdir, "theta_true.npy"), theta_true.numpy())
    np.save(os.path.join(args.outdir, "post_mean.npy"), samples.mean(dim=1).numpy())
    np.save(os.path.join(args.outdir, "post_sd.npy"), samples.std(dim=1).numpy())
    rec.to_csv(os.path.join(args.outdir, "recovery.csv"), index=False)

    out = dict(
        checkpoint=os.path.abspath(args.checkpoint),
        checkpoint_mtime=os.path.getmtime(args.checkpoint),
        label=args.label,
        model_name=args.model_name,
        autoregressive=autoregressive,
        param_names=param_names,
        species=SPECIES, t_max=float(T_MAX), pulse_interval=float(PULSE_INTERVAL),
        P=int(P), num_trials=int(T),
        p_success_train_values=list(getattr(saved_cfg, "P_SUCCESS_TRAIN_VALUES", ())),
        n_datasets=int(args.n_datasets), post_samples=S, n_bins=int(args.n_bins),
        seed=int(args.seed), device=device,
        sbc=sbc_out,
        sbc_verdict=verdict,
        sbc_verdict_bonferroni=verdict_bonf,
        sbc_n_reject_chi2=int(actual_rej),
        sbc_n_reject_chi2_bonferroni=int(actual_rej_bonf),
        sbc_power_check_ok=bool(power_ok),
        sbc_power_rejections=corrupt_rej,
        recovery={row.param: {k: v for k, v in row._asdict().items() if k not in ("Index", "param")}
                  for row in rec.itertuples()},
        prior_sd={n: float(s) for n, s in zip(param_names, prior_sd)},
    )
    json_path = os.path.join(args.outdir, "score.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 78)
    print(f"SBC verdict            : {verdict} "
          f"({actual_rej}/{n_par} params reject uniformity at alpha=0.05)")
    print(f"SBC verdict (Bonf.)    : {verdict_bonf} "
          f"({actual_rej_bonf}/{n_par} at alpha=0.05/{n_par})")
    print(f"SBC power check        : {'OK' if power_ok else 'WEAK'} "
          f"(corrupted posteriors rejected: {corrupt_rej} of {n_par})")
    print(f"mean R^2               : {rec.r2.mean():.3f}")
    print(f"mean RMSE/prior SD     : {rec.rmse_over_prior_sd.mean():.3f}")
    print(f"mean sq z (want ~1)    : {rec.mean_sq_z.mean():.3f}")
    print(f"JSON                   : {json_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
