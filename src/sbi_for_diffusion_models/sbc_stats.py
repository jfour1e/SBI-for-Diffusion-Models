"""Rank-uniformity statistics and rank histograms for simulation-based calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def uniformity(ranks: np.ndarray, n_rank_draws: int, n_bins: int) -> dict:
    """Chi-square GOF of ranks against discrete uniform on {0..n_rank_draws}."""
    edges = np.linspace(-0.5, n_rank_draws + 0.5, n_bins + 1)
    obs, _ = np.histogram(ranks, bins=edges)
    exp = np.full(n_bins, len(ranks) / n_bins)
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    p = float(stats.chi2.sf(chi2, df=n_bins - 1))
    # KS test against the continuous uniform.
    ks = stats.kstest((ranks + 0.5) / (n_rank_draws + 1), "uniform")
    return dict(chi2=chi2, chi2_p=p, ks_stat=float(ks.statistic),
                ks_p=float(ks.pvalue), mean_rank=float(ranks.mean()),
                expected_mean_rank=n_rank_draws / 2.0)


def report(df: pd.DataFrame, label: str, alpha: float = 0.05) -> dict:
    n = len(df)
    n_bad_chi2 = int((df.chi2_p < alpha).sum())
    n_bad_ks = int((df.ks_p < alpha).sum())
    expected = alpha * n
    print(f"\n  [{label}] {n} scalars, alpha={alpha}")
    print(f"    chi-square rejections: {n_bad_chi2}/{n} (chance expectation {expected:.1f})")
    print(f"    KS rejections:         {n_bad_ks}/{n} (chance expectation {expected:.1f})")
    print(f"    min chi2 p={df.chi2_p.min():.4g}   min KS p={df.ks_p.min():.4g}")
    worst = df.nsmallest(6, "chi2_p")[["scalar", "chi2_p", "ks_p", "mean_rank"]]
    print(f"    least uniform scalars:\n{worst.to_string(index=False)}")
    by_site = df.assign(rej=df.chi2_p < alpha).groupby("site").rej.agg(["sum", "count"])
    print(f"    rejections by site:\n{by_site.to_string()}")
    return dict(n_scalars=n, n_reject_chi2=n_bad_chi2, n_reject_ks=n_bad_ks,
                expected_by_chance=expected,
                min_chi2_p=float(df.chi2_p.min()), min_ks_p=float(df.ks_p.min()),
                by_site={str(k): int(v) for k, v in by_site["sum"].items()})


def plot_ranks(ranks, names, outpath, title, *, n_rank_draws: int, n_bins: int) -> None:
    """One rank histogram per site, with the binomial 95% band for a uniform null."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sites: dict[str, list[int]] = {}
    for j, nm in enumerate(names):
        sites.setdefault(nm.split("[")[0], []).append(j)

    n = len(sites)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.3), squeeze=False)
    for ax, (site, idx) in zip(axes[0], sites.items()):
        pooled = ranks[:, idx].reshape(-1)
        ax.hist(pooled, bins=n_bins, range=(-0.5, n_rank_draws + 0.5),
                color="steelblue", alpha=0.75)
        exp = len(pooled) / n_bins
        ax.axhline(exp, color="black", ls="--", lw=1, label="uniform")
        sd = np.sqrt(len(pooled) * (1 / n_bins) * (1 - 1 / n_bins))
        ax.axhspan(exp - 1.96 * sd, exp + 1.96 * sd, color="grey", alpha=0.22,
                   label="95% band")
        ax.set_title(f"{site}  ({len(idx)} scalars)", fontsize=10)
        ax.set_xlabel("rank of truth")
        ax.legend(fontsize=6.5)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close(fig)
