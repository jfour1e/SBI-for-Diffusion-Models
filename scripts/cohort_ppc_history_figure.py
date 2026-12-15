#!/usr/bin/env python
"""Choice-history diagnostics of the cohort PPC runs (cohort_ppc_simulate.py output), one row per fit:

  A  P(choice equals the choice k trials back), k = 1..32, observed vs predictive 95% band
  B  P(repeat | previous trial correct) by tercile of the group's observed RT on those trials
  C  mean RT of repeats minus mean RT of switches, after a correct trial

Statistics pool trials within a group. Writes OUT_DIR/ppc_history.{png,svg,pdf,csv}, caption, manifest.

Usage:
  MODE=unit .venv/bin/python scripts/cohort_ppc_history_figure.py     (OUT_DIR default cohort_npe_runs/ppc_history_<MODE>)
  REPLOT=1 redraws from the written csv / manifest.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from model_param_figures import GROUP_COLOR, INK, PANEL_LETTERS, SPECIES_GROUPS, SURFACE  # noqa: E402
from cohort_ppc_summary import _style, sha256  # noqa: E402

FITS = [
    ("Mouse", "cohort_npe_runs/ens_mousew4/real"),
    ("Marmoset 70-30", "cohort_npe_runs/ens_marm3_all49/real_70-30"),
    ("Marmoset 60-40", "cohort_npe_runs/ens_marm3_all49/real_60-40"),
    ("Marmoset randomProb", "cohort_npe_runs/ens_marm3_all49/real_randomProb"),
    ("Human", "cohort_npe_runs/ens_varn_t50_h147/real"),
]
LAGS = (1, 2, 4, 8, 16, 32)
TERCILES = ("fast", "middle", "slow")


def history_stats(obs, grp, groups, edges, ch, rt):
    """ch, rt (K, N) -> lag (K, G, L), win-stay by RT tercile (K, G, 3), repeat - switch RT (K, G)."""
    pos = obs["pos"]
    correct = ch == obs["correct_right"][None]
    rep = np.zeros_like(ch)
    rep[:, 1:] = ch[:, 1:] == ch[:, :-1]
    prev_ok = np.zeros_like(ch)
    prev_ok[:, 1:] = correct[:, :-1]
    ac = prev_ok & (pos >= 1)[None]
    K, G = len(ch), len(groups)
    lag, ws, drt = np.empty((K, G, len(LAGS))), np.empty((K, G, 3)), np.empty((K, G))
    for i, k in enumerate(LAGS):
        r = np.zeros_like(ch)
        r[:, k:] = ch[:, k:] == ch[:, :-k]
        for j, g in enumerate(groups):
            lag[:, j, i] = r[:, (pos >= k) & (grp == g)].mean(1)
    for j, g in enumerate(groups):
        m = grp == g
        a, rp, t = ac[:, m], rep[:, m], rt[:, m]
        b = np.digitize(t, edges[g])
        for i in range(3):
            sel = a & (b == i)
            ws[:, j, i] = (rp & sel).sum(1) / sel.sum(1)
        drt[:, j] = (t * (rp & a)).sum(1) / (rp & a).sum(1) - (t * (~rp & a)).sum(1) / (~rp & a).sum(1)
    return lag, ws, drt


def fit_table(label: str, fit_dir: str, mode: str) -> tuple[pd.DataFrame, dict]:
    ppc_dir = os.path.join(fit_dir, f"ppc_{mode}")
    obs = dict(np.load(os.path.join(ppc_dir, "observed.npz")))
    files = sorted(glob.glob(os.path.join(ppc_dir, "sim_*.npz")))
    with open(files[0][:-4] + ".json") as f:
        species = json.load(f)["species"]
    order, display = SPECIES_GROUPS[species][:2]
    groups = [g for g in order if g in set(obs["groups"])]
    N = len(obs["rt"])
    grp = np.repeat(obs["groups"], obs["n"])
    obs["pos"] = np.arange(N) - np.maximum.accumulate(np.where(obs["session_start"], np.arange(N), 0))
    after_ok = np.r_[False, (obs["choice_right"] == obs["correct_right"])[:-1]] & (obs["pos"] >= 1)
    edges = {g: np.quantile(obs["rt"][after_ok & (grp == g)], [1 / 3, 2 / 3]) for g in groups}

    o = history_stats(obs, grp, groups, edges, obs["choice_right"][None], obs["rt"][None])
    parts = []
    for fn in files:
        s = np.load(fn)
        parts.append(history_stats(obs, grp, groups, edges, s["choice_right"], s["rt"]))
    sims = [np.concatenate([p[i] for p in parts]) for i in range(3)]

    rows = []
    for (stat, xs), ob, sm in zip((("lag", LAGS), ("win_stay_rt", TERCILES), ("rt_repeat_minus_switch", ("",))), o, sims):
        ob, sm = ob.reshape(1, len(groups), -1), sm.reshape(len(sm), len(groups), -1)
        for j, g in enumerate(groups):
            for i, x in enumerate(xs):
                lo, med, hi = np.nanquantile(sm[:, j, i], [0.025, 0.5, 0.975])
                rows.append(dict(fit=label, species=species, group=g, display=display[g], stat=stat, x=x,
                                 observed=ob[0, j, i], pred_median=med, pred_lo95=lo, pred_hi95=hi, R=len(sm)))
    counts = {g: len(np.unique(obs["owners"][obs["groups"] == g])) for g in groups}
    prov = {"ppc_dir": ppc_dir, "species": species, "groups": groups, "counts": counts,
            "rt_tercile_edges_s": {g: edges[g].round(4).tolist() for g in groups},
            "files": {os.path.basename(p): sha256(p) for p in [os.path.join(ppc_dir, "observed.npz")] + files}}
    print(f"{label}: R={len(sims[0])}", flush=True)
    return pd.DataFrame(rows), prov


def make_figure(df: pd.DataFrame, provs: dict, out_base: str, fs: float = 1.25) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    labels = [f for f, _ in FITS if f in set(df.fit)]
    fig, axes = plt.subplots(len(labels), 3, figsize=(7.2 * fs ** 0.55, 2.0 * len(labels) * fs ** 0.55),
                             gridspec_kw={"width_ratios": [1.25, 1.1, 0.8]}, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    lab = lambda ax, x, y: (ax.set_xlabel(x, fontsize=7 * fs, color=INK), ax.set_ylabel(y, fontsize=7 * fs, color=INK))  # noqa: E731
    for r, label in enumerate(labels):
        d = df[df.fit == label]
        groups, counts = provs[label]["groups"], provs[label]["counts"]
        G = len(groups)

        ax = axes[r, 0]
        for g in groups:
            q = d[(d.group == g) & (d.stat == "lag")]
            x = q.x.astype(float)
            ax.fill_between(x, q.pred_lo95, q.pred_hi95, color=GROUP_COLOR[g], alpha=0.3, lw=0)
            ax.plot(x, q.observed, color=GROUP_COLOR[g], lw=1.0 * fs, marker="o", ms=2.2 * fs,
                    label=f"{q.display.iloc[0]} (n={counts[g]})")
        ax.set_xscale("log", base=2)
        ax.set_xticks(LAGS)
        ax.set_xticklabels([str(k) for k in LAGS])
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (0.75 if G > 2 else 0.5) * (hi - lo))
        ax.legend(frameon=False, fontsize=5.8 * fs, handlelength=1.2, title=label, title_fontsize=6.2 * fs,
                  loc="upper right")
        lab(ax, "Lag k (trials)" if r == len(labels) - 1 else "", "P(same choice as k back)")

        for c, stat, xs in ((1, "win_stay_rt", TERCILES), (2, "rt_repeat_minus_switch", ("",))):
            ax = axes[r, c]
            width = 0.8 / G
            for i, x in enumerate(xs):
                for j, g in enumerate(groups):
                    q = d[(d.group == g) & (d.stat == stat) & (d.x.astype(str) == str(x))].iloc[0]
                    xx = (i if c == 1 else 0) - 0.4 + width * (j + 0.5)
                    ax.vlines(xx, q.pred_lo95, q.pred_hi95, color=GROUP_COLOR[g], lw=3.2 * fs, alpha=0.55)
                    ax.hlines(q.pred_median, xx - width * 0.3, xx + width * 0.3, color=GROUP_COLOR[g], lw=1.0 * fs)
                    ax.plot(xx, q.observed, marker="D", ms=2.6 * fs, color=INK, zorder=5)
            ax.tick_params(axis="x", length=0)
            if c == 1:
                ax.set_xticks(range(3))
                ax.set_xticklabels(TERCILES, fontsize=6.3 * fs, color=INK)
                lab(ax, "RT tercile" if r == len(labels) - 1 else "", "P(repeat | prev. correct)")
            else:
                ax.set_xticks([-0.4 + width * (j + 0.5) for j in range(G)])
                ax.set_xticklabels([d[d.group == g].display.iloc[0] for g in groups], fontsize=6.3 * fs, color=INK)
                ax.axhline(0, color=INK, lw=0.5 * fs, ls=":", zorder=0)
                lab(ax, "", "RT repeat − switch (s)")
                ax.set_xlim(-0.5, 0.5)

    for r in range(len(labels)):
        for c in range(3):
            _style(axes[r, c], fs)
    for c in range(3):
        axes[0, c].text(-0.3, 1.12, PANEL_LETTERS[c], transform=axes[0, c].transAxes, fontsize=10 * fs,
                        fontweight="bold", color=INK, va="top", ha="left")
    handles = [Line2D([], [], color=INK, marker="D", ls="", ms=2.6 * fs, label="observed"),
               Patch(color="0.6", alpha=0.55, label="model, 95% predictive interval")]
    fig.tight_layout(h_pad=1.2 * fs, w_pad=1.4 * fs)
    fig.legend(handles=handles, frameon=False, fontsize=6.3 * fs, loc="lower center", ncol=2, handlelength=1.0,
               bbox_to_anchor=(0.5, 1.0))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=600, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def caption(df: pd.DataFrame, mode: str) -> str:
    R = int(df.R.min())
    how = ("each unit's parameters drawn from its own posterior" if mode == "unit"
           else "population parameters drawn from the posterior, then new units from the population")
    return (
        "Choice-history posterior-predictive checks of the cohort NPE fits, one row per fit "
        f"({R} simulated replicates per fit, {how}; trials replayed in observed order on the recorded flashes, "
        "with the model's own choices driving the history term). Coloured bands and bars: 95% predictive "
        "intervals (bar tick = median); black diamonds and coloured lines: observed. Trials are pooled within group. "
        "(A) Probability that a choice equals the choice k trials earlier in the same session. A gap that is "
        "the same at k = 32 as at k = 1 is a persistent side preference, not a one-trial-back effect. "
        "(B) Probability of repeating the previous choice after a correct trial, split at terciles of the "
        "group's observed RT on those trials (same edges for data and model). "
        "(C) Mean RT of repeats minus mean RT of switches, after a correct trial.\n")


def main() -> None:
    mode = os.environ.get("MODE", "unit")
    out_dir = os.environ.get("OUT_DIR", f"cohort_npe_runs/ppc_history_{mode}")
    os.makedirs(out_dir, exist_ok=True)
    if os.environ.get("REPLOT") == "1":
        df = pd.read_csv(os.path.join(out_dir, "ppc_history.csv"))
        df["x"] = df["x"].fillna("").astype(str)
        with open(os.path.join(out_dir, "ppc_history_manifest.json")) as f:
            provs = json.load(f)["fits"]
        make_figure(df, provs, os.path.join(out_dir, "ppc_history"))
        return
    tables, provs = [], {}
    for label, fit_dir in FITS:
        t, p = fit_table(label, fit_dir, mode)
        tables.append(t)
        provs[label] = p
    df = pd.concat(tables, ignore_index=True)
    df.insert(0, "mode", mode)
    df.to_csv(os.path.join(out_dir, "ppc_history.csv"), index=False)
    make_figure(df, provs, os.path.join(out_dir, "ppc_history"))
    with open(os.path.join(out_dir, "ppc_history_caption.txt"), "w") as f:
        f.write(caption(df, mode))
    with open(os.path.join(out_dir, "ppc_history_manifest.json"), "w") as f:
        json.dump({"mode": mode, "fits": provs}, f, indent=1)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
