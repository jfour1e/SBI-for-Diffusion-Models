#!/usr/bin/env python
"""Validate a cohort NPE on held-out simulated cohorts: SBC, coverage, contraction, recovery.

Quantities: every phi dimension, plus group contrasts mu[g] - mu[ref] per unit parameter.
Per-cohort group sizes are saved next to the posterior so SBC can be stratified by cohort size.

Env vars:
  RUN_DIR      default $OUT_DIR, then cohort_npe_runs/pilot (reads best.pt, writes eval/)
  RUN_DIRS     colon-separated member runs; the posterior is their equal-weight mixture
               (default RUN_DIR alone). RUN_DIR is then only the output location.
  SPLIT        corpus split to evaluate (default val); outputs go to eval/ or eval_<SPLIT>/
  CORPUS_DIR   default cohort_corpus/lapse_noleak_ar_human_v2 (reads <SPLIT>_*.npz)
  N_POST       posterior samples per cohort (default 1000)
  REF_GROUP    default TD
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from cohort_npe_train import batch_design, batch_x, build, load_split  # noqa: E402


def quantities(phi: np.ndarray, hp, ref: int) -> tuple[np.ndarray, list[str]]:
    """phi (..., d_phi) -> (..., Q): phi itself, then mu[g] - mu[ref] for g != ref."""
    G, D = hp.n_groups, hp.d_unit
    m = phi[..., : G * D].reshape(*phi.shape[:-1], G, D)
    names = hp.phi_names()
    cols = [phi]
    for g in range(G):
        if g != ref:
            cols.append(m[..., g, :] - m[..., ref, :])
            names += [f"contrast[{hp.groups[g]}-{hp.groups[ref]}].{p}" for p in hp.unit_prior.param_names]
    return np.concatenate(cols, -1), names


def load_members(run_dirs: list[str], dev) -> tuple[list, object, object]:
    """Returns (nets, layout, hp); layout is the training CohortDesign or DesignSampler."""
    nets, layout, hp = [], None, None
    for d in run_dirs:
        ck = torch.load(os.path.join(d, "best.pt"), map_location=dev, weights_only=False)
        net, lay, h = build(ck["meta"], dev)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        if layout is not None and (lay.to_dict() != layout.to_dict() or h != hp):
            raise SystemExit(f"{d} was trained on a different design/hyperprior")
        nets.append(net)
        layout, hp = lay, h
    return nets, layout, hp


def sample_mixture(nets, x, n_trials, group_idx, n_post: int) -> np.ndarray:
    """x (1, N, T, F), n_trials/group_idx (1, N) -> (n_post, d_phi), split evenly across members."""
    sizes = [n_post // len(nets) + (i < n_post % len(nets)) for i in range(len(nets))]
    return np.concatenate([net.sample(x, n_trials, group_idx, m)[:, 0].cpu().numpy()
                           for net, m in zip(nets, sizes) if m > 0])


def main() -> None:
    run_dir = os.environ.get("RUN_DIR", os.environ.get("OUT_DIR", "cohort_npe_runs/pilot"))
    corpus_dir = os.environ.get("CORPUS_DIR", "cohort_corpus/lapse_noleak_ar_human_v2")
    run_dirs = os.environ.get("RUN_DIRS", run_dir).split(":")
    split = os.environ.get("SPLIT", "val")
    n_post = int(os.environ.get("N_POST", "1000"))
    out_dir = os.path.join(run_dir, "eval" if split == "val" else f"eval_{split}")
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    nets, layout, hp = load_members(run_dirs, dev)
    print(f"members: {run_dirs}", flush=True)
    ref = layout.groups.index(os.environ.get("REF_GROUP", "TD"))

    va = load_split(corpus_dir, split)
    K = va["phi"].shape[0]
    post = np.empty((n_post, K, hp.d_phi), dtype=np.float32)
    for k in range(K):
        idx = np.array([k])
        x = batch_x(va, idx, dev)
        n_trials, group_idx = batch_design(va, idx, dev)
        post[:, k] = sample_mixture(nets, x, n_trials, group_idx, n_post)
    group_counts = np.stack([(va["group_idx"] == g).sum(1) for g in range(hp.n_groups)], 1)

    q_true, names = quantities(va["phi"], hp, ref)
    q_post, _ = quantities(post, hp, ref)
    prior_draws, _ = quantities(hp.sample(20000, np.random.default_rng(0)), hp, ref)
    prior_sd = prior_draws.std(0)

    ranks = (q_post < q_true[None]).sum(0)  # (K, Q)
    lo, hi = np.percentile(q_post, [5, 95], axis=0)
    lo50, hi50 = np.percentile(q_post, [25, 75], axis=0)
    pm, psd = q_post.mean(0), q_post.std(0)
    rows = []
    n_bins = 10
    for j, name in enumerate(names):
        counts = np.histogram(ranks[:, j], bins=n_bins, range=(0, n_post))[0]
        exp = K / n_bins
        rows.append({
            "quantity": name,
            "cov90": float(((q_true[:, j] >= lo[:, j]) & (q_true[:, j] <= hi[:, j])).mean()),
            "cov50": float(((q_true[:, j] >= lo50[:, j]) & (q_true[:, j] <= hi50[:, j])).mean()),
            "sbc_chi2": float(((counts - exp) ** 2 / exp).sum()),
            "contraction": float(1 - np.median(psd[:, j]) / prior_sd[j]),
            "r2": float(1 - ((pm[:, j] - q_true[:, j]) ** 2).mean() / q_true[:, j].var()),
            "zscore_sd": float(((pm[:, j] - q_true[:, j]) / psd[:, j]).std()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    np.savez(os.path.join(out_dir, f"posterior_{split}.npz"), post=post, phi=va["phi"],
             group_counts=group_counts, groups=np.array(layout.groups))
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df.round(3).to_string(index=False))
    sizes = pd.DataFrame(group_counts, columns=list(layout.groups)).describe().loc[["min", "50%", "max"]]
    print(f"\nK={K} {split} cohorts; SBC chi2 df={n_bins - 1}, 95% crit {16.92}\ncohort sizes:\n{sizes.to_string()}")

    Q = len(names)
    ncol = 7
    nrow = int(np.ceil(Q / ncol))
    for kind in ("ranks", "recovery"):
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.4 * ncol, 2.0 * nrow))
        for j, ax in enumerate(axes.flat):
            if j >= Q:
                ax.axis("off")
                continue
            if kind == "ranks":
                ax.hist(ranks[:, j], bins=n_bins, range=(0, n_post), color="0.4")
                ax.axhline(K / n_bins, color="k", lw=0.8)
            else:
                ax.errorbar(q_true[:, j], pm[:, j], yerr=psd[:, j], fmt=".", ms=2, lw=0.4, color="0.3")
                a, b = q_true[:, j].min(), q_true[:, j].max()
                ax.plot([a, b], [a, b], "k-", lw=0.8)
            ax.set_title(names[j], fontsize=6)
            ax.tick_params(labelsize=5)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{kind}.png"), dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
