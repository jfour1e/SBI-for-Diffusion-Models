#!/usr/bin/env python
"""Validate a cohort NPE on held-out simulated cohorts: SBC, coverage, contraction, recovery.

Quantities: every phi dimension, plus group contrasts mu[g] - mu[ref] per unit parameter.
For random-design corpora the same metrics are also written per tercile of cohort size
(total N and each group's N). With a unit head, per-unit posteriors p(z_i | cohort) are
scored the same way, pooled over units and split by group; animal corpora also score the
per-animal posteriors (metrics_animals.csv). Corpora with a per-cohort `condition` get every
metrics file split by condition (column `condition`, plus `all`).

Env vars:
  RUN_DIR      default $OUT_DIR, then cohort_npe_runs/pilot (reads best.pt, writes eval/)
  RUN_DIRS     colon-separated member runs; the posterior is their equal-weight mixture
               (default RUN_DIR alone). RUN_DIR is then only the output location.
  SPLIT        corpus split to evaluate (default val); outputs go to eval/ or eval_<SPLIT>/
  EVAL_NAME    output subdirectory of RUN_DIR, overriding the above
  CORPUS_DIR   default cohort_corpus/lapse_noleak_ar_human_v2 (reads <SPLIT>_*.npz)
  N_POST       posterior samples per cohort (default 1000)
  N_POST_UNIT  per-unit posterior samples (default 200)
  REF_GROUP    default TD (WT for animal corpora)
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
from cohort_npe_train import batch_design, batch_x, build, is_animal, load_split  # noqa: E402

from sbi_for_diffusion_models.cohort_npe import sample_population, sample_population_animal  # noqa: E402

N_BINS = 10
CHI2_CRIT = 16.92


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
        net, lay, h = build(ck["meta"], dev, unit_head=bool(ck.get("unit_head", False)))
        net.load_state_dict(ck["state_dict"])
        net.eval()
        if layout is not None and (lay.to_dict() != layout.to_dict() or h != hp):
            raise SystemExit(f"{d} was trained on a different design/hyperprior")
        if nets and nets[0].unit_head != net.unit_head:
            raise SystemExit("members disagree on unit_head")
        nets.append(net)
        layout, hp = lay, h
    return nets, layout, hp


def _member_sizes(n_members: int, n_post: int) -> list[int]:
    return [n_post // n_members + (i < n_post % n_members) for i in range(n_members)]


def sample_mixture(nets, x, design, n_post: int) -> np.ndarray:
    """x (1, N, T, F), design = batch_design tuple -> (n_post, d_phi), split evenly across members."""
    return np.concatenate([net.sample(x, *design, m)[:, 0].cpu().numpy()
                           for net, m in zip(nets, _member_sizes(len(nets), n_post)) if m > 0])


def sample_units_mixture(nets, x, design, n_post: int, level: str = "units") -> np.ndarray:
    """x (1, N, T, F) -> (n_post, N, D) posterior samples in unconstrained units; level units | animals."""
    fn = "sample_units" if level == "units" else "sample_animals"
    return np.concatenate([getattr(net, fn)(x, *design, m)[0][:, 0].cpu().numpy()
                           for net, m in zip(nets, _member_sizes(len(nets), n_post)) if m > 0])


def unit_prior_sd(hp, n: int = 20000, level: str = "units") -> np.ndarray:
    """Marginal prior SD of a unit's (or animal's) z per parameter, (D,)."""
    gi = (np.arange(n) % hp.n_groups)[:, None]
    rng = np.random.default_rng(0)
    if level == "units" and hp.session_level:
        _, _, z = sample_population_animal(hp, gi, np.zeros((n, 1), dtype=np.int64), rng)
    else:
        _, z = sample_population(hp, gi, rng)
    return z[:, 0, :].std(0)


class UnitStats:
    """Accumulates per-unit posterior summaries over cohorts: rank, mean, sd, 90% and 50% bounds."""

    def __init__(self, K: int, N: int, D: int, n_post: int):
        self.n_post = n_post
        self.rank = np.zeros((K, N, D), dtype=np.int32)
        self.mean = np.zeros((K, N, D), dtype=np.float32)
        self.sd = np.zeros((K, N, D), dtype=np.float32)
        self.b90 = np.zeros((2, K, N, D), dtype=np.float32)
        self.b50 = np.zeros((2, K, N, D), dtype=np.float32)

    def add(self, k: int, zs: np.ndarray, z_true: np.ndarray) -> None:
        self.rank[k] = (zs < z_true[None]).sum(0)
        self.mean[k], self.sd[k] = zs.mean(0), zs.std(0)
        self.b90[:, k] = np.percentile(zs, [5, 95], axis=0)
        self.b50[:, k] = np.percentile(zs, [25, 75], axis=0)

    def rows(self, z_true, valid, group_idx, groups, pnames, prior_sd) -> pd.DataFrame:
        rows = []
        for g, grp in [(None, "all")] + list(enumerate(groups)):
            m = valid if g is None else valid & (group_idx == g)
            t, mean, sd, r = z_true[m], self.mean[m], self.sd[m], self.rank[m]
            lo, hi, lo50, hi50 = self.b90[0][m], self.b90[1][m], self.b50[0][m], self.b50[1][m]
            for d, p in enumerate(pnames):
                counts = np.histogram(r[:, d], bins=N_BINS, range=(0, self.n_post))[0]
                exp = len(t) / N_BINS
                z = (mean[:, d] - t[:, d]) / sd[:, d]
                rows.append({
                    "group": grp, "param": p, "n_units": int(len(t)),
                    "cov90": float(((t[:, d] >= lo[:, d]) & (t[:, d] <= hi[:, d])).mean()),
                    "cov50": float(((t[:, d] >= lo50[:, d]) & (t[:, d] <= hi50[:, d])).mean()),
                    "sbc_chi2": float(((counts - exp) ** 2 / exp).sum()),
                    "contraction": float(1 - np.median(sd[:, d]) / prior_sd[d]),
                    "r2": float(1 - ((mean[:, d] - t[:, d]) ** 2).mean() / t[:, d].var()),
                    "zscore_sd": float(z.std()), "mean_z": float(z.mean()),
                })
        return pd.DataFrame(rows)

    def save(self, path: str, z_true, group_idx, **extra) -> None:
        np.savez(path, mean=self.mean, sd=self.sd, rank=self.rank, z=z_true, group_idx=group_idx,
                 n_post=self.n_post, **extra)


def metric_rows(q_true: np.ndarray, q_post: np.ndarray, prior_sd: np.ndarray, names: list[str],
                ranks: np.ndarray | None = None, n_post: int | None = None) -> pd.DataFrame:
    """q_true (K, Q), q_post (S, K, Q) -> one row per quantity. `ranks` (K, Q) overrides the rank computation."""
    n_post = q_post.shape[0] if n_post is None else n_post
    if ranks is None:
        ranks = (q_post < q_true[None]).sum(0)
    lo, hi = np.percentile(q_post, [5, 95], axis=0)
    lo50, hi50 = np.percentile(q_post, [25, 75], axis=0)
    pm, psd = q_post.mean(0), q_post.std(0)
    K = q_true.shape[0]
    rows = []
    for j, name in enumerate(names):
        counts = np.histogram(ranks[:, j], bins=N_BINS, range=(0, n_post))[0]
        exp = K / N_BINS
        z = (pm[:, j] - q_true[:, j]) / psd[:, j]
        rows.append({
            "quantity": name,
            "cov90": float(((q_true[:, j] >= lo[:, j]) & (q_true[:, j] <= hi[:, j])).mean()),
            "cov50": float(((q_true[:, j] >= lo50[:, j]) & (q_true[:, j] <= hi50[:, j])).mean()),
            "sbc_chi2": float(((counts - exp) ** 2 / exp).sum()),
            "contraction": float(1 - np.median(psd[:, j]) / prior_sd[j]),
            "r2": float(1 - ((pm[:, j] - q_true[:, j]) ** 2).mean() / q_true[:, j].var()),
            "zscore_sd": float(z.std()),
            "mean_z": float(z.mean()),
        })
    return pd.DataFrame(rows)


def strata_by_n(group_counts: np.ndarray, groups) -> list[tuple[str, str, int, int, np.ndarray]]:
    """Terciles of total N and of each group's N: (variable, stratum, n_lo, n_hi, cohort mask)."""
    out = []
    cols = {"N_total": group_counts.sum(1), **{f"N_{g}": group_counts[:, i] for i, g in enumerate(groups)}}
    for var, n in cols.items():
        if n.min() == n.max():
            continue
        edges = np.quantile(n, [0, 1 / 3, 2 / 3, 1])
        for s, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            mask = (n >= a) & ((n < b) if s < 2 else (n <= b))
            if mask.sum() >= N_BINS:
                out.append((var, ("lo", "mid", "hi")[s], int(n[mask].min()), int(n[mask].max()), mask))
    return out


def plot_grid(names, draw, path, ncol: int = 7) -> None:
    Q = len(names)
    nrow = int(np.ceil(Q / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.4 * ncol, 2.0 * nrow))
    for j, ax in enumerate(np.atleast_1d(axes).flat):
        if j >= Q:
            ax.axis("off")
            continue
        draw(ax, j)
        ax.set_title(names[j], fontsize=6)
        ax.tick_params(labelsize=5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    run_dir = os.environ.get("RUN_DIR", os.environ.get("OUT_DIR", "cohort_npe_runs/pilot"))
    corpus_dir = os.environ.get("CORPUS_DIR", "cohort_corpus/lapse_noleak_ar_human_v2")
    run_dirs = os.environ.get("RUN_DIRS", run_dir).split(":")
    split = os.environ.get("SPLIT", "val")
    n_post = int(os.environ.get("N_POST", "1000"))
    n_post_unit = int(os.environ.get("N_POST_UNIT", "200"))
    out_dir = os.path.join(run_dir, os.environ.get("EVAL_NAME", "eval" if split == "val" else f"eval_{split}"))
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    nets, layout, hp = load_members(run_dirs, dev)
    unit_head = nets[0].unit_head
    print(f"members: {run_dirs} unit_head={unit_head}", flush=True)
    ref = layout.groups.index(os.environ.get("REF_GROUP", "WT" if is_animal(layout) else "TD"))
    pnames = list(hp.unit_prior.param_names)

    va = load_split(corpus_dir, split)
    K, N = va["group_idx"].shape
    D = hp.d_unit
    animal = "z_animal" in va
    post = np.empty((n_post, K, hp.d_phi), dtype=np.float32)
    valid = va["group_idx"] != -1                                   # (K, N)
    if unit_head:
        units = UnitStats(K, N, D, n_post_unit)
        if animal:
            animals = UnitStats(K, va["animal_group_idx"].shape[1], D, n_post_unit)
    for k in range(K):
        idx = np.array([k])
        x = batch_x(va, idx, dev)
        design = batch_design(va, idx, dev)
        post[:, k] = sample_mixture(nets, x, design, n_post)
        if unit_head:
            units.add(k, sample_units_mixture(nets, x, design, n_post_unit), va["z"][k])
            if animal:
                animals.add(k, sample_units_mixture(nets, x, design, n_post_unit, "animals"), va["z_animal"][k])
    count_idx = va["animal_group_idx"] if animal else va["group_idx"]
    group_counts = np.stack([(count_idx == g).sum(1) for g in range(hp.n_groups)], 1)

    q_true, names = quantities(va["phi"], hp, ref)
    q_post, _ = quantities(post, hp, ref)
    prior_draws, _ = quantities(hp.sample(20000, np.random.default_rng(0)), hp, ref)
    prior_sd = prior_draws.std(0)
    ranks = (q_post < q_true[None]).sum(0)  # (K, Q)
    pm, psd = q_post.mean(0), q_post.std(0)

    cond_masks = [(None, np.ones(K, dtype=bool))]
    if "condition" in va:
        cond_names = list(layout.conditions)
        cond_masks = [("all", cond_masks[0][1])] + [(c, va["condition"] == i) for i, c in enumerate(cond_names)
                                                    if (va["condition"] == i).any()]

    def by_condition(fn) -> pd.DataFrame:
        parts = []
        for c, mask in cond_masks:
            d = fn(mask)
            if c is not None:
                d.insert(0, "condition", c)
            parts.append(d)
        return pd.concat(parts, ignore_index=True)

    df = by_condition(lambda m: metric_rows(q_true[m], q_post[:, m], prior_sd, names, ranks[m]))
    df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    np.savez(os.path.join(out_dir, f"posterior_{split}.npz"), post=post, phi=va["phi"],
             group_counts=group_counts, groups=np.array(layout.groups),
             **({"condition": va["condition"]} if "condition" in va else {}))
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(df.round(3).to_string(index=False))
    if "condition" in va:
        summ = df[~df["quantity"].str.contains("p_lapse")].groupby("condition", sort=False).agg(
            chi2_fail=("sbc_chi2", lambda c: int((c > CHI2_CRIT).sum())), n=("sbc_chi2", "size"),
            cov90_min=("cov90", "min"), cov90_mean=("cov90", "mean"), zsd_min=("zscore_sd", "min"),
            zsd_max=("zscore_sd", "max"), abs_mean_z_max=("mean_z", lambda c: float(np.abs(c).max())))
        summ.insert(0, "K", [int(m.sum()) for _, m in cond_masks])
        print(f"\nper condition, p_lapse excluded:\n{summ.round(3).to_string()}")
    sizes = pd.DataFrame(group_counts, columns=list(layout.groups)).describe().loc[["min", "50%", "max"]]
    print(f"\nK={K} {split} cohorts; SBC chi2 df={N_BINS - 1}, 95% crit {CHI2_CRIT}\ncohort sizes:\n{sizes.to_string()}")

    strata = strata_by_n(group_counts, layout.groups)
    if strata:
        parts = []
        for var, stratum, n_lo, n_hi, mask in strata:
            d = metric_rows(q_true[mask], q_post[:, mask], prior_sd, names, ranks[mask])
            d.insert(0, "K", int(mask.sum()))
            d.insert(0, "n_hi", n_hi)
            d.insert(0, "n_lo", n_lo)
            d.insert(0, "stratum", stratum)
            d.insert(0, "variable", var)
            parts.append(d)
        by_n = pd.concat(parts, ignore_index=True)
        by_n.to_csv(os.path.join(out_dir, "metrics_by_n.csv"), index=False)
        summ = by_n.groupby(["variable", "stratum", "n_lo", "n_hi", "K"], sort=False).agg(
            chi2_fail=("sbc_chi2", lambda c: int((c > CHI2_CRIT).sum())), chi2_max=("sbc_chi2", "max"),
            cov90_min=("cov90", "min"), zsd_max=("zscore_sd", "max"),
            abs_mean_z_max=("mean_z", lambda c: float(np.abs(c).max()))).reset_index()
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(f"\nby cohort size (chi2 fails out of {len(names)} quantities):\n"
                  f"{summ.round(3).to_string(index=False)}")

    plot_grid(names, lambda ax, j: (ax.hist(ranks[:, j], bins=N_BINS, range=(0, n_post), color="0.4"),
                                    ax.axhline(K / N_BINS, color="k", lw=0.8)),
              os.path.join(out_dir, "ranks.png"))

    def recovery(ax, j):
        ax.errorbar(q_true[:, j], pm[:, j], yerr=psd[:, j], fmt=".", ms=2, lw=0.4, color="0.3")
        a, b = q_true[:, j].min(), q_true[:, j].max()
        ax.plot([a, b], [a, b], "k-", lw=0.8)
    plot_grid(names, recovery, os.path.join(out_dir, "recovery.png"))

    if not unit_head:
        return
    levels = [("units", units, va["z"], valid, va["group_idx"])]
    if animal:
        levels.append(("animals", animals, va["z_animal"], va["animal_group_idx"] != -1, va["animal_group_idx"]))
    for level, st, z_true, m_valid, gidx in levels:
        psd_u = unit_prior_sd(hp, level=level)
        du = by_condition(lambda m: st.rows(z_true, m_valid & m[:, None], gidx, layout.groups, pnames, psd_u))
        du.to_csv(os.path.join(out_dir, f"metrics_{level}.csv"), index=False)
        st.save(os.path.join(out_dir, f"posterior_{level}_{split}.npz"), z_true, gidx,
                **({"n_trials": va["n_trials"]} if level == "units" else {}))
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(f"\n{level}-level posteriors ({int(m_valid.sum())} {level}):\n{du.round(3).to_string(index=False)}")
        r_all = st.rank[m_valid]
        plot_grid(pnames, lambda ax, d: (ax.hist(r_all[:, d], bins=N_BINS, range=(0, n_post_unit), color="0.4"),
                                         ax.axhline(len(r_all) / N_BINS, color="k", lw=0.8)),
                  os.path.join(out_dir, f"ranks_{level}.png"))


if __name__ == "__main__":
    main()
