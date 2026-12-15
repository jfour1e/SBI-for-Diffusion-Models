#!/usr/bin/env python
"""Vineland-3 ABC vs the human model parameters and accuracy: scatter figure,
correlation heatmaps, stats table and caption (written to OUTDIR, default figures_vabs/).

Usage: PYTHONPATH=src .venv/bin/python scripts/vabs_figure.py
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from model_param_figures import (  # noqa: E402
    AXIS, GROUP_COLOR, INK, OKABE_ITO, PARAM_LABEL, SURFACE,
)
from prior_robustness_figures import SERIES  # noqa: E402
MERGED = os.environ.get("MERGED_CSV", os.path.join(ROOT, "vabs_outputs/subjects_merged.csv"))
OUTDIR = os.environ.get("OUTDIR", os.path.join(ROOT, "figures_vabs"))
FONT_SCALE = float(os.environ.get("FONT_SCALE", 1.6))
N_BOOT = int(os.environ.get("N_BOOT", 10000))
SEED = 0

GROUP_ORDER = ["TD", "ASD", "PMS"]
PANEL_LETTERS = "ABCDEFGH"

MEASURES = ["a0", "v", "B", "tau", "w_corr", "w_err", "accuracy"]
XLABEL = dict(PARAM_LABEL, accuracy="P(correct)")
SHORT = {"a0": "$a_0$", "v": "$v$", "B": "$B$", "tau": r"$\tau$", "w_corr": "$w_{corr}$",
         "w_err": "$w_{err}$", "accuracy": "accuracy"}
VABS_SCALES = {"vabs_abc": "Composite", "vabs_communication_std": "Communication",
               "vabs_daily_living_std": "Daily living", "vabs_socialization_std": "Socialization"}
DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
    "vabs_div", [SERIES[1], "#f0efec", SERIES[0]])


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def boot_ci(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float]:
    """Percentile bootstrap CI for Spearman rho, resampling subjects."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    rs = np.array([stats.spearmanr(x[i], y[i])[0] for i in idx])
    rs = rs[np.isfinite(rs)]
    return float(np.quantile(rs, .025)), float(np.quantile(rs, .975))


def partial_rho(df: pd.DataFrame, feat: str, controls: list[np.ndarray]) -> tuple[float, float]:
    """Spearman partial correlation of `feat` with the ABC composite."""
    X = np.column_stack([np.ones(len(df))] + controls)
    rx, ry = stats.rankdata(df[feat]), stats.rankdata(df.vabs_abc)
    ex = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    r = float(np.corrcoef(ex, ey)[0, 1])
    dof = len(df) - 2 - (X.shape[1] - 1)
    t = r * np.sqrt(dof / max(1e-12, 1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), dof))


def stats_table(df: pd.DataFrame) -> pd.DataFrame:
    grp = list(pd.get_dummies(df.group, drop_first=True).astype(float).to_numpy().T)
    acc = stats.rankdata(df.accuracy)
    rows = []
    for m in MEASURES:
        x, y = df[m].to_numpy(float), df.vabs_abc.to_numpy(float)
        rho, p = stats.spearmanr(x, y)
        lo, hi = boot_ci(x, y)
        rg, pg = partial_rho(df, m, grp)
        if m == "accuracy":
            ra, pa = np.nan, np.nan
        else:
            ra, pa = partial_rho(df, m, grp + [acc])
        rows.append({"measure": m, "n": len(df), "rho": rho, "ci_lo": lo, "ci_hi": hi, "p": p,
                     "rho_ctrl_group": rg, "p_ctrl_group": pg,
                     "rho_ctrl_group_accuracy": ra, "p_ctrl_group_accuracy": pa})
    t = pd.DataFrame(rows)
    t["q_fdr"] = multipletests(t.p, method="fdr_bh")[1]
    return t


def heatmap_table(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman rho for every (scope, measure, VABS scale), BH-FDR within each scope."""
    rows = []
    scopes = [("pooled", df)] + [(g, df[df.group == g]) for g in GROUP_ORDER]
    for scope, d in scopes:
        for m in MEASURES:
            for vb in VABS_SCALES:
                if len(d) < 4:
                    rows.append({"scope": scope, "measure": m, "vabs": vb, "n": len(d),
                                 "rho": np.nan, "p": np.nan})
                    continue
                rho, p = stats.spearmanr(d[m].to_numpy(float), d[vb].to_numpy(float))
                rows.append({"scope": scope, "measure": m, "vabs": vb, "n": len(d),
                             "rho": float(rho), "p": float(p)})
    t = pd.DataFrame(rows)
    for sc, idx in t.groupby("scope").groups.items():
        sub = t.loc[idx]
        ok = sub.p.notna()
        if ok.any():
            t.loc[sub.index[ok], "q_fdr"] = multipletests(sub.p[ok], method="fdr_bh")[1]
    return t


def _draw_heat(ax, sub: pd.DataFrame, fs: float, row_labels: bool, title: str | None):
    mat = sub.pivot(index="measure", columns="vabs", values="rho").reindex(
        index=MEASURES, columns=list(VABS_SCALES))
    qm = sub.pivot(index="measure", columns="vabs", values="q_fdr").reindex_like(mat)
    im = ax.imshow(mat.to_numpy(float), cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(mat.shape[1]), list(VABS_SCALES.values()), rotation=35, ha="right",
                  fontsize=6.3 * fs, color=INK)
    ax.set_yticks(range(mat.shape[0]),
                  [SHORT[m] for m in mat.index] if row_labels else [],
                  fontsize=7.2 * fs, color=INK)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iloc[i, j]
            if not np.isfinite(v):
                continue
            q = qm.iloc[i, j]
            mark = stars(q) if np.isfinite(q) else ""
            txt = f"{v:+.2f}".replace("0.", ".") + ("" if mark == "n.s." else f"\n{mark}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.9 * fs, linespacing=0.95,
                    color=INK if abs(v) < .55 else SURFACE)
    if title:
        ax.set_title(title, fontsize=7.5 * fs, color=INK, pad=3 * fs)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def _heat_cbar(fig, im, axes, fs):
    cb = fig.colorbar(im, ax=list(axes), fraction=0.030, pad=0.025)
    cb.set_label(r"Spearman $\rho$", fontsize=7.0 * fs, color=INK)
    cb.ax.tick_params(labelsize=6.0 * fs, colors=INK, length=2)
    cb.outline.set_visible(False)


def make_heatmaps(t: pd.DataFrame, df: pd.DataFrame, outdir: str, fs: float) -> None:
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})

    # pooled
    n = int(t[t.scope == "pooled"].n.max())
    fig, ax = plt.subplots(figsize=(3.0 * fs ** 0.55, 4.0 * fs ** 0.55), layout="constrained")
    ax.set_facecolor(SURFACE)
    im = _draw_heat(ax, t[t.scope == "pooled"], fs, True, f"All subjects  (n = {n})")
    _heat_cbar(fig, im, [ax], fs)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(outdir, f"human_vabs_heatmap.{ext}"), dpi=600,
                    facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

    # split by group
    fig, axes = plt.subplots(1, 3, figsize=(7.6 * fs ** 0.55, 3.5 * fs ** 0.55),
                             layout="constrained")
    im = None
    for k, (a, g) in enumerate(zip(axes, GROUP_ORDER)):
        a.set_facecolor(SURFACE)
        n = int((df.group == g).sum())
        im = _draw_heat(a, t[t.scope == g], fs, k == 0, f"{g}  (n = {n})")
        a.text(-0.34 if k == 0 else -0.12, 1.18, PANEL_LETTERS[k], transform=a.transAxes,
               fontsize=10 * fs, fontweight="bold", color=INK, va="top", ha="left")
    _heat_cbar(fig, im, axes, fs)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(outdir, f"human_vabs_heatmap_by_group.{ext}"), dpi=600,
                    facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def _style(ax, fs):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.6 * fs)
    ax.grid(False)
    ax.set_facecolor(SURFACE)
    ax.tick_params(labelsize=6.3 * fs, colors=INK, width=0.6 * fs)


def _letter(ax, k, fs, dx=-0.30):
    ax.text(dx, 1.14, PANEL_LETTERS[k], transform=ax.transAxes, fontsize=10 * fs,
            fontweight="bold", color=INK, va="top", ha="left")


def stars(q: float) -> str:
    return "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "n.s."


def make_figure(df: pd.DataFrame, t: pd.DataFrame, out_base: str, fs: float) -> None:
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 4, figsize=(9.8 * fs ** 0.55, 4.9 * fs ** 0.55))
    ax = axes.ravel()
    ts = t.set_index("measure")

    for k, m in enumerate(MEASURES):
        a = ax[k]
        _style(a, fs)
        _letter(a, k, fs)
        for g in GROUP_ORDER:
            d = df[df.group == g]
            if len(d):
                a.scatter(d[m], d.vabs_abc, s=7.0 * fs ** 0.7, color=GROUP_COLOR[g],
                          alpha=0.85, linewidth=0, label=g, zorder=2)
        # Theil-Sen line
        sl, ic, *_ = stats.theilslopes(df.vabs_abc.to_numpy(float), df[m].to_numpy(float))
        xs = np.array([df[m].min(), df[m].max()])
        a.plot(xs, ic + sl * xs, color=INK, lw=1.0 * fs, zorder=3)
        r = ts.loc[m]
        a.set_xlabel(XLABEL[m], fontsize=7.5 * fs, color=INK, labelpad=1.5 * fs)
        a.text(0.04, 0.965, f"$\\rho$ = {r.rho:+.2f}  {stars(r.q_fdr)}", transform=a.transAxes,
               fontsize=6.6 * fs, color=INK, va="top", ha="left", zorder=5,
               bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2, alpha=0.85))
        if k % 4 == 0:
            a.set_ylabel("VABS composite", fontsize=7.5 * fs, color=INK)

    # H: effect-size summary
    a = ax[7]
    _style(a, fs)
    _letter(a, 7, fs)
    o = t.iloc[t.rho.abs().sort_values().index]
    ypos = np.arange(len(o))
    a.axvline(0, color=INK, lw=0.6 * fs, ls=(0, (3, 3)), zorder=1)
    a.hlines(ypos, o.ci_lo, o.ci_hi, color=OKABE_ITO["gray"], lw=1.0 * fs, zorder=2)
    a.scatter(o.rho, ypos, s=22 * fs ** 0.7, color=INK, zorder=4, label="raw")
    a.scatter(o.rho_ctrl_group, ypos, s=18 * fs ** 0.7, facecolor=SURFACE,
              edgecolor=INK, linewidth=0.7 * fs, zorder=3, label="group-controlled")
    a.set_yticks(ypos, [SHORT[m] for m in o.measure], fontsize=7.0 * fs, color=INK)
    a.set_xlabel(r"Spearman $\rho$ with VABS", fontsize=7.5 * fs, color=INK, labelpad=1.5 * fs)
    a.legend(fontsize=5.8 * fs, frameon=False, loc="upper left", handletextpad=0.3,
             labelspacing=0.25, borderpad=0.1, bbox_to_anchor=(-0.02, 1.02))
    a.set_xlim(min(o.ci_lo.min(), o.rho_ctrl_group.min()) - 0.30, o.ci_hi.max() + 0.06)

    handles = [plt.Line2D([], [], marker="o", ls="", color=GROUP_COLOR[g],
                          markersize=3.6 * fs ** 0.7,
                          label=f"{g} (n={int((df.group == g).sum())})") for g in GROUP_ORDER]
    fig.legend(handles=handles, fontsize=6.3 * fs, frameon=False, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, -0.035),
               labelspacing=0.28, handletextpad=0.5, columnspacing=1.6)
    fig.tight_layout(h_pad=2.4 * fs, w_pad=1.9 * fs)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=600, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def caption(df: pd.DataFrame, t: pd.DataFrame) -> str:
    ts = t.set_index("measure")
    sig = [m for m in MEASURES if ts.loc[m, "q_fdr"] < .05]
    lines = [
        "Adaptive function and the accumulator parameters in humans.",
        "",
        f"Each panel plots one subject's Vineland-3 Adaptive Behavior Composite (y) against "
        f"one fitted quantity (x), n = {len(df)} ("
        + ", ".join(f"{g} {int((df.group == g).sum())}" for g in GROUP_ORDER) + "). "
        "Panels A-F are the six free parameters of the lapse_noleak_ar_human_v2 accumulator "
        "(A $a_0$, B $v$, C $B$, D $\\tau$, E $w_{corr}$, F $w_{err}$), posterior means from the "
        "per-subject stage-1 fit. Panel G is observed accuracy, the behavioural reference. The "
        "line is a Theil-Sen fit. Colour marks diagnostic group and is annotation only: the "
        "Vineland composite is treated as a continuous measure and no statistic here is "
        "computed within or between groups.",
        "",
        "Panel H gives every effect size on one axis: filled points are the raw Spearman rho "
        "with the bootstrap 95% CI (10,000 resamples of subjects), open points are the same "
        "correlation after partialling out diagnostic group, which asks whether an association "
        "is more than a between-group difference.",
        "",
        "human_vabs_heatmap: the same seven measures against all four Vineland scales, pooled "
        "over subjects. Diverging ramp, neutral grey at zero, so the sign of an association is "
        "readable without consulting the key. Stars are BH-FDR within the 28 cells of the panel.",
        "",
        "human_vabs_heatmap_by_group: the same matrix split TD / ASD / PMS. This is a SECONDARY "
        "view. A Vineland standard score is continuous and the pooled panel is the primary "
        f"analysis; splitting it costs power and PMS has only {int((df.group == 'PMS').sum())} subjects, so a single "
        "influential subject can move a cell from null to |rho| > 0.8. Read panel C as "
        "descriptive and do not quote a PMS cell on its own. The four scales correlate 0.82-0.95 "
        "with each other, so the four columns are not four independent tests.",
        "",
        f"rho is Spearman. Stars are BH-FDR across the {len(MEASURES)} measures in this figure: "
        "*** q<.001, ** q<.01, * q<.05.",
        "",
    ]
    for m in MEASURES:
        r = ts.loc[m]
        s = (f"  {m:9s} rho = {r.rho:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}], "
             f"p = {r.p:.4f}, q = {r.q_fdr:.4f}; group-controlled rho = "
             f"{r.rho_ctrl_group:+.2f} (p = {r.p_ctrl_group:.3f})")
        if np.isfinite(r.rho_ctrl_group_accuracy):
            s += (f"; +accuracy-controlled rho = {r.rho_ctrl_group_accuracy:+.2f} "
                  f"(p = {r.p_ctrl_group_accuracy:.3f})")
        lines.append(s)
    lines += [
        "",
        "Reading the accuracy control. v correlates "
        f"{stats.spearmanr(df.v, df.accuracy)[0]:.2f} with observed accuracy, so partialling "
        "accuracy out of v is close to partialling the measure out of itself. Read that column "
        "as 'does this parameter say anything raw performance does not', not as evidence "
        "against a relationship.",
        "",
        "p_lapse is fitted but not shown: it has negative common-test R^2 in humans and carries "
        "no recoverable information. The three Vineland subscales are not shown either; they "
        "correlate 0.82-0.95 with the composite. Both are in vabs_outputs/ from "
        "scripts/vabs_correlations.py.",
    ]
    return "\n".join(lines)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_csv(MERGED)
    need = set(MEASURES) | {"vabs_abc", "group"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"{MERGED} lacks {sorted(missing)}; run scripts/vabs_correlations.py first")
    df = df.dropna(subset=list(need)).copy()

    t = stats_table(df)
    t.to_csv(os.path.join(OUTDIR, "human_vabs_tests.csv"), index=False)
    ht = heatmap_table(df)
    ht.to_csv(os.path.join(OUTDIR, "human_vabs_heatmap.csv"), index=False)
    base = os.path.join(OUTDIR, "human_vabs")
    make_figure(df, t, base, FONT_SCALE)
    make_heatmaps(ht, df, OUTDIR, FONT_SCALE)
    cap = caption(df, t)
    with open(os.path.join(OUTDIR, "human_vabs_caption.txt"), "w") as f:
        f.write(cap + "\n")
    with open(os.path.join(OUTDIR, "human_vabs_manifest.json"), "w") as f:
        json.dump({"script": os.path.relpath(__file__, ROOT),
                   "run": datetime.now().isoformat(timespec="seconds"),
                   "input": {"path": MERGED, "sha256": sha256(MERGED)},
                   "n": len(df), "per_group": df.group.value_counts().to_dict(),
                   "measures": MEASURES, "vabs_score": "vabs_abc (Adaptive Behavior Composite)",
                   "dropped": {"p_lapse": "unrecoverable in humans (negative common-test R^2)",
                               "vabs_subscales": "rho 0.82-0.95 with the composite",
                               "derived_and_secondary_behaviour":
                                   "log(v*B), log(B/v), |a0-0.5|, RT CV, P(right), "
                                   "repeat probabilities, post-error reset"},
                   "n_boot": N_BOOT, "seed": SEED}, f, indent=2)

    print(t[["measure", "n", "rho", "ci_lo", "ci_hi", "p", "q_fdr",
             "rho_ctrl_group", "rho_ctrl_group_accuracy"]].round(3).to_string(index=False))
    print("\npooled heatmap (rho, q in brackets):")
    pv = ht[ht.scope == "pooled"].pivot(index="measure", columns="vabs", values="rho")
    print(pv.reindex(index=MEASURES).round(3).to_string())
    print(f"\nwrote {base}.{{png,svg,pdf}}, human_vabs_heatmap{{,_by_group}}.{{png,svg,pdf}}, "
          "+ tests/heatmap/caption/manifest")


if __name__ == "__main__":
    main()
