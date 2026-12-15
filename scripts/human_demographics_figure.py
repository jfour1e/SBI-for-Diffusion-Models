#!/usr/bin/env python
"""Task sample demographics: (A) VABS composite histogram, (B) task accuracy vs VABS, for every
person in geode_trials_clean2 with > MIN_TRIALS trials and a Vineland-3 score.

VABS is each person's earliest scored visit. Accuracy is pooled over all of a person's trials
(omissions counted wrong). FMR1, 16p and DYRK1A are pooled as NDD.

Usage: .venv/bin/python scripts/human_demographics_figure.py
Out:   figures_vabs/human_demographics.{png,svg,pdf} + _values.csv, _caption.txt, _manifest.json
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from model_param_figures import GROUP_COLOR, INK, OKABE_ITO, SURFACE, sha256  # noqa: E402
from vabs_figure import _letter, _style  # noqa: E402
from vabs_regression import fit, hdi  # noqa: E402

VABS = os.path.join(ROOT, "geode_vineland3_abc.csv")
TRIALS = os.path.join(ROOT, "geode_trials_clean2_filtered_allspecies_format.csv")
OUTDIR = os.environ.get("OUTDIR", os.path.join(ROOT, "figures_vabs"))
FS = float(os.environ.get("FONT_SCALE", 1.6))
MIN_TRIALS = int(os.environ.get("MIN_TRIALS", 10))
MIN_FIT_N = int(os.environ.get("MIN_FIT_N", 5))
CRITERION = 0.62
BIN_WIDTH = 5
GROUPS = ["TD", "ASD", "PMS", "NDD"]
POOL = {"FMR1": "NDD", "FXS": "NDD", "16p": "NDD", "DYRK1A": "NDD"}
COLOR = {**{g: GROUP_COLOR[g] for g in ("TD", "ASD", "PMS")}, "NDD": OKABE_ITO["vermillion"]}


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    v = pd.read_csv(VABS)
    v["vabs_abc"] = v.vabs_abc_std.fillna(v.vabs_abc_std_provisional)
    v["group"] = v.group.replace(POOL)
    v = (v[v.vabs_abc.notna()].sort_values(["geoid", "visit_suffix"])
          .drop_duplicates("geoid")[["geoid", "group", "visit_suffix", "vabs_abc"]])

    h = pd.read_csv(TRIALS, usecols=["geoID", "group", "outcome"], low_memory=False)
    t = (h.assign(correct=h.outcome == "correct").groupby("geoID")
          .agg(group=("group", "first"), n_trials=("correct", "size"),
               accuracy=("correct", "mean")).reset_index().rename(columns={"geoID": "geoid"}))
    t["group_raw"] = t.group
    t["group"] = t.group.replace(POOL)
    unknown = set(t.group) - set(GROUPS)
    if unknown:
        raise SystemExit(f"unmapped groups {unknown}")
    notes = {"task_people": int(len(t)),
             "task_people_per_group": t.group.value_counts().to_dict(),
             "ndd_composition": t[t.group == "NDD"].group_raw.value_counts().to_dict()}
    notes["task_people_le_min_trials"] = int((t.n_trials <= MIN_TRIALS).sum())
    t = t[t.n_trials > MIN_TRIALS]
    b = t.merge(v[["geoid", "group", "vabs_abc"]], on="geoid", how="left",
                suffixes=("", "_vabs"))
    clash = b[b.group_vabs.notna() & (b.group_vabs != b.group)]
    if len(clash):
        raise SystemExit(f"group label differs between files: {clash.geoid.tolist()}")
    notes["task_people_without_vabs"] = b[b.vabs_abc.isna()].geoid.tolist()
    notes["no_vabs_rows"] = list(b[b.vabs_abc.isna()][["geoid", "group"]].itertuples(index=False))
    b = b[b.vabs_abc.notna()].drop(columns="group_vabs")
    return b[["geoid", "group", "vabs_abc"]], b, notes


def fit_lines(b: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Independent Bayesian regression of accuracy on VABS per group, on pooled z scale."""
    xm, xs = b.vabs_abc.mean(), b.vabs_abc.std(ddof=1)
    ym, ys = b.accuracy.mean(), b.accuracy.std(ddof=1)
    rows, lines = [], {}
    for k, g in enumerate(GROUPS):
        d = b[b.group == g]
        if len(d) < MIN_FIT_N:
            continue
        post, diag = fit(((d.vabs_abc - xm) / xs).to_numpy(float),
                         ((d.accuracy - ym) / ys).to_numpy(float), seed=k,
                         target_accept=0.99)
        xg = np.linspace(d.vabs_abc.min(), d.vabs_abc.max(), 60)
        mu = post["alpha"][:, None] + post["beta"][:, None] * ((xg - xm) / xs)[None]
        lines[g] = (xg, ym + ys * mu.mean(0), *(ym + ys * np.quantile(mu, [.025, .975], 0)))
        slope = post["beta"] * ys / xs * 100 * 10
        lo, hi = hdi(slope)
        blo, bhi = hdi(post["beta"])
        rows.append({"group": g, "n": len(d), "slope_pct_per_10_vabs": float(slope.mean()),
                     "slope_lo": lo, "slope_hi": hi, "beta_std": float(post["beta"].mean()),
                     "beta_lo": blo, "beta_hi": bhi,
                     "p_dir": float(max((slope > 0).mean(), (slope < 0).mean())), **diag})
    return pd.DataFrame(rows), lines


def make_figure(v: pd.DataFrame, b: pd.DataFrame, fits: pd.DataFrame, lines: dict,
                n_task: dict, out_base: str, fs: float) -> None:
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4 * fs ** 0.55, 3.0 * fs ** 0.55))
    fig.patch.set_facecolor(SURFACE)
    lo = BIN_WIDTH * (np.floor(min(v.vabs_abc.min(), b.vabs_abc.min()) / BIN_WIDTH) - 1)
    hi = BIN_WIDTH * np.ceil(max(v.vabs_abc.max(), b.vabs_abc.max()) / BIN_WIDTH + 1e-9)
    bins = np.arange(lo, hi + BIN_WIDTH, BIN_WIDTH)
    present = [g for g in GROUPS if (v.group == g).any()]

    _style(a1, fs)
    _letter(a1, 0, fs, dx=-0.20)
    a1.hist([v.loc[v.group == g, "vabs_abc"] for g in present], bins=bins, stacked=True,
            color=[COLOR[g] for g in present], edgecolor=SURFACE, linewidth=0.3 * fs)
    a1.set_xlabel("VABS composite", fontsize=7.5 * fs, color=INK)
    a1.set_ylabel("number of participants", fontsize=7.5 * fs, color=INK)
    a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOR[g],
                                     label=f"{g} ({int((v.group == g).sum())} of {n_task[g]})")
                       for g in present],
              fontsize=6.0 * fs, frameon=False, loc="upper right", handlelength=1.0,
              labelspacing=0.25, borderpad=0.1)

    _style(a2, fs)
    _letter(a2, 1, fs, dx=-0.20)
    a2.axhline(100 * CRITERION, color=INK, lw=0.7 * fs, ls=(0, (4, 3)), zorder=1)
    for g in GROUPS:
        d = b[b.group == g]
        if len(d):
            a2.scatter(d.vabs_abc, 100 * d.accuracy, s=9 * fs ** 0.7, color=COLOR[g],
                       alpha=0.85, linewidth=0, zorder=2 + (g != "ASD"),
                       label=f"{g} (n={len(d)})")
    for g, (xg, mu, lo, hi) in lines.items():
        a2.fill_between(xg, 100 * lo, 100 * hi, color=COLOR[g], alpha=0.15, linewidth=0,
                        zorder=1)
        a2.plot(xg, 100 * mu, color=COLOR[g], lw=1.4 * fs, zorder=4)
    a2.text(0.03, 0.97, "slope, % correct per 10 VABS points", transform=a2.transAxes,
            fontsize=5.3 * fs, color=INK, va="top", ha="left", zorder=6)
    for j, r in enumerate(fits.itertuples()):
        sig = "*" if (r.slope_lo > 0 or r.slope_hi < 0) else "n.s."
        a2.text(0.03, 0.97 - 0.075 * (j + 1),
                f"{r.group}: {r.slope_pct_per_10_vabs:+.1f} [{r.slope_lo:+.1f}, "
                f"{r.slope_hi:+.1f}] {sig}", transform=a2.transAxes, fontsize=5.6 * fs,
                color=COLOR[r.group], va="top", ha="left", zorder=6,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.8, alpha=0.85))
    lo_y, hi_y = a2.get_ylim()
    a2.set_ylim(lo_y, hi_y + (hi_y - lo_y) * 0.42)
    a2.set_yticks([t for t in a2.get_yticks() if lo_y <= t <= 100])
    a2.set_xlim(bins[0], bins[-1])
    a2.set_xlabel("VABS composite", fontsize=7.5 * fs, color=INK)
    a2.set_ylabel("% correct", fontsize=7.5 * fs, color=INK)
    a1.set_xlim(bins[0], bins[-1])
    fig.tight_layout(w_pad=2.0 * fs)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=600, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def caption(v: pd.DataFrame, b: pd.DataFrame, fits: pd.DataFrame, notes: dict) -> str:
    below = b[b.accuracy < CRITERION]
    comp = ", ".join(f"{g} {n}" for g, n in notes["ndd_composition"].items())
    L = ["Task sample: adaptive function and task accuracy.", "",
         f"Everyone who ran the task (geode_trials_clean2, > {MIN_TRIALS} trials), whether or "
         f"not they met the inclusion criterion: the same people as the learning-criterion "
         f"figure. Legend counts are 'people with a VABS score, of all people in the task sample': "
         + ", ".join(f"{g} {int((b.group == g).sum())} of {notes['task_people_per_group'][g]}"
                     for g in GROUPS)
         + f". NDD pools the remaining diagnoses (task sample: {comp}). No Vineland-3 score, "
         "so not plotted: " + ", ".join(
             f"{r.geoid} ({r.group})" for r in notes["no_vabs_rows"]) + ".", "",
         f"(A) Vineland-3 Adaptive Behavior Composite, earliest scored visit per person, "
         f"stacked by group, {BIN_WIDTH}-point bins.", "",
         "(B) Task accuracy against the same VABS score. Accuracy is pooled over all of a person's trials and visits in "
         "geode_trials_clean2, omissions counted wrong. The dashed line is the 62% inclusion "
         "threshold; inclusion is applied per visit (>= 62% and >= 150 trials), so a person "
         f"pooled just below the line can still be included. {len(below)} people sit below "
         "the line (" + ", ".join(f"{g} {n}" for g, n in below.group.value_counts().items())
         + ").", "",
         f"Lines in B are independent Bayesian linear regressions of accuracy on VABS within "
         f"each group with n >= {MIN_FIT_N}, drawn over that group's VABS range with the 95% "
         "interval of the mean; no information is shared across groups. Fitted on the pooled "
         "z scale with intercept and slope Normal(0, 1) and residual SD HalfNormal(1). "
         "Slopes printed in the panel and below: percentage points of accuracy per 10 VABS "
         "points, 95% HDI; * marks an HDI that excludes zero."]
    for _, r in fits.iterrows():
        L.append(f"  {r.group:4s} n = {r.n}: {r.slope_pct_per_10_vabs:+.1f} "
                 f"[{r.slope_lo:+.1f}, {r.slope_hi:+.1f}], P(dir) = {r.p_dir:.3f}; "
                 f"R-hat {r.rhat:.3f}, divergences {r['div']}")
    small = [g for g in GROUPS if 0 < (b.group == g).sum() < MIN_FIT_N]
    if small:
        L.append(f"  No line for {', '.join(small)} (n < {MIN_FIT_N}).")
    return "\n".join(L)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    v, b, notes = load()
    base = os.path.join(OUTDIR, "human_demographics")
    fits, lines = fit_lines(b)
    fits.to_csv(f"{base}_fits.csv", index=False)
    make_figure(v, b, fits, lines, notes["task_people_per_group"], base, FS)
    out = v.merge(b[["geoid", "n_trials", "accuracy"]], on="geoid", how="outer")
    out.to_csv(f"{base}_values.csv", index=False)
    with open(f"{base}_caption.txt", "w") as f:
        f.write(caption(v, b, fits, notes) + "\n")
    with open(f"{base}_manifest.json", "w") as f:
        json.dump({"script": os.path.relpath(__file__, ROOT),
                   "run": datetime.now().isoformat(timespec="seconds"),
                   "inputs": {p: sha256(p) for p in (VABS, TRIALS)},
                   "panel_A_per_group": v.group.value_counts().to_dict(),
                   "panel_B_per_group": b.group.value_counts().to_dict(),
                   "min_trials": MIN_TRIALS,
                   "notes": {k: val for k, val in notes.items() if k != "no_vabs_rows"}},
                  f, indent=2)
    print("A:", v.group.value_counts().to_dict())
    print("B:", b.group.value_counts().to_dict())
    print(notes)


if __name__ == "__main__":
    main()
