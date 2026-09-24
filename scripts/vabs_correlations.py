"""Vineland-3 (VABS) scores vs fitted accumulator parameters and task behaviour, humans.

Joins stage-1 fits, per-subject behaviour and VABS (via human_geoid_crosswalk.csv), takes
the VABS visit closest to the task visit, and writes correlation tables, partial
correlations, posterior-propagated Spearman rho, heatmaps and scatters to OUTDIR.

Env: VABS_CSV, CROSSWALK, COHORT_CSV, GROUPS (default TD,ASD,PMS), PARAMS_CSV, BEHAV_CSV, OUTDIR, MIN_N (default 8), N_DRAWS (500).

Usage: PYTHONPATH=src .venv/bin/python scripts/vabs_correlations.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings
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
from model_param_figures import GROUP_COLOR, PARAM_LABEL  # noqa: E402
from prior_robustness_figures import INK, SERIES, SURFACE  # noqa: E402
VABS_CSV = os.environ.get("VABS_CSV", os.path.join(ROOT, "geode_vineland3_abc.csv"))
CROSSWALK = os.environ.get("CROSSWALK", os.path.join(ROOT, "human_geoid_crosswalk.csv"))
COHORT_CSV = os.environ.get("COHORT_CSV", os.path.join(ROOT, "human_cohort_geode_171.csv"))
PARAMS_CSV = os.environ.get("PARAMS_CSV", os.path.join(ROOT, "group_outputs_humans_geode171/all_subjects.csv"))
GROUPS = [g for g in os.environ.get("GROUPS", "TD,ASD,PMS").split(",") if g]
BEHAV_CSV = os.environ.get("BEHAV_CSV", os.path.join(ROOT, "figures_behaviour/human_per_subject.csv"))
OUTDIR = os.environ.get("OUTDIR", os.path.join(ROOT, "vabs_outputs"))
MIN_N = int(os.environ.get("MIN_N", 8))
N_DRAWS = int(os.environ.get("N_DRAWS", 500))
SEED = 0

# p_lapse is excluded from FDR families.
PARAMS = ["a0", "v", "B", "tau", "w_corr", "w_err", "p_lapse"]
DERIVED = {"log_vB": "log(v*B): accuracy driver",
           "log_B_over_v": "log(B/v): RT driver",
           "a0_dev": "|a0 - 0.5|: start-point bias magnitude"}
BEHAV = ["accuracy", "median_rt", "rt_cv", "p_right", "p_rep_correct", "p_rep_error", "reset"]
VABS = {"vabs_abc": "ABC (composite)", "vabs_communication_std": "Communication",
        "vabs_daily_living_std": "Daily living", "vabs_socialization_std": "Socialization"}
FEATURE_LABEL = {**PARAM_LABEL,
                 "p_lapse": "$p_{lapse}$ (unrecoverable)", "log_vB": "log($v \\cdot B$)",
                 "log_B_over_v": "log($B/v$)", "a0_dev": "$|a_0-0.5|$",
                 "accuracy": "accuracy", "median_rt": "median RT", "rt_cv": "RT CV",
                 "p_right": "P(right)", "p_rep_correct": "P(repeat | correct)",
                 "p_rep_error": "P(repeat | error)", "reset": "post-error reset"}
GROUP_ORDER = ["TD", "ASD", "PMS"]
INK2, MUTED = "#52514e", "#8a8983"
DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
    "vabs_div", [SERIES[1], "#f0efec", SERIES[0]])


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def file_record(path: str, role: str) -> dict:
    st = os.stat(path)
    return {"role": role, "path": path, "size_bytes": st.st_size,
            "mtime_iso": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            "sha256": sha256(path)}


# ----------------------------------------------------------------------------- loading
def load_vabs() -> pd.DataFrame:
    """All VABS visits with a usable ABC, one row per (geoid, visit)."""
    v = pd.read_csv(VABS_CSV)
    v["geoid"] = v.geoid.astype(str).str.strip().str.upper()
    v["vabs_visit"] = pd.to_numeric(v.visit_suffix, errors="coerce")
    v = v[v.vabs_visit.notna()].copy()
    if v.duplicated(["geoid", "vabs_visit"]).any():
        raise SystemExit("VABS: duplicate (geoid, visit) rows")
    v["vabs_abc"] = v.vabs_abc_std.fillna(v.vabs_abc_std_provisional)
    v["vabs_abc_provisional"] = v.vabs_abc_std.isna() & v.vabs_abc_std_provisional.notna()
    keep = ["geoid", "vabs_visit", "is_first_visit", "group", "norming_age", "vabs_abc",
            "vabs_abc_provisional", "vabs_communication_std", "vabs_daily_living_std",
            "vabs_socialization_std", "flag_incomplete_items", "flag_raw_ceiling"]
    return v[keep].rename(columns={"group": "group_vabs", "norming_age": "age"})


def pick_visit(df: pd.DataFrame, vabs: pd.DataFrame) -> pd.DataFrame:
    """Per subject, take the VABS visit closest to the task visit (ties -> earlier)."""
    have = vabs[vabs.vabs_abc.notna()]
    j = df.merge(have, on="geoid", how="left")
    if "task_visit_known" not in j:
        j["task_visit_known"] = j.task_visit.notna()
    j["visit_gap"] = (j.vabs_visit - j.task_visit.fillna(1)).abs()
    j = (j.assign(_unk=~j.task_visit_known.astype(bool))
           .sort_values(["subject", "visit_gap", "_unk", "vabs_visit"])
           .drop_duplicates("subject", keep="first").drop(columns="_unk"))
    j["same_visit"] = j.visit_gap.eq(0) & j.task_visit_known.astype(bool)
    j["n_vabs_visits"] = j.geoid.map(have.geoid.value_counts()).fillna(0).astype(int)
    return j


def load_subjects() -> tuple[pd.DataFrame, dict]:
    params = pd.read_csv(PARAMS_CSV)
    n_fitted = len(params)
    dropped_groups = params[~params.group.isin(GROUPS)].group.value_counts().to_dict()
    params = params[params.group.isin(GROUPS)].copy()
    behav = pd.read_csv(BEHAV_CSV)
    xw = pd.read_csv(CROSSWALK)
    keep = [c for c in ("geoid", "name", "task_visit", "group_trials") if c in xw.columns]
    xw = xw[keep].drop_duplicates("name")
    if "task_visit" not in xw:
        xw["task_visit"] = 1.0
    if xw.groupby("name").geoid.nunique().gt(1).any():
        raise SystemExit("crosswalk: a username maps to more than one GEO id")
    geo_reassigned = []
    if COHORT_CSV:
        # Subject = GEO id; one crosswalk row per pooled task visit (username).
        c = (pd.read_csv(COHORT_CSV, usecols=["name", "session_id"], low_memory=False)
               .drop_duplicates("session_id"))
        c = c.merge(xw.rename(columns={"name": "session_id", "geoid": "geoid_xw"}),
                    on="session_id", how="left")
        geo_reassigned = (c[c.geoid_xw.notna() & (c.geoid_xw.str.upper() != c.name.str.upper())]
                          [["session_id", "name", "geoid_xw"]]
                          .rename(columns={"name": "geoid_cohort"}).to_dict("records"))
        c["task_visit_known"] = c.task_visit.notna()
        xw = c.assign(geoid=c.name.str.upper())[["geoid", "name", "session_id", "task_visit",
                                                  "task_visit_known", "group_trials"]]

    df = params.merge(behav.drop(columns=["group"], errors="ignore"), on="subject", how="left",
                      suffixes=("", "_behav"))
    df = df.merge(xw.rename(columns={"name": "subject"}), on="subject", how="left")
    unlinked = df[df.geoid.isna()].subject.drop_duplicates().tolist()
    df = pick_visit(df[df.geoid.notna()].copy(), load_vabs())
    no_vabs = df[df.vabs_abc.isna()].subject.tolist()
    df = df[df.vabs_abc.notna()].copy()

    for c in ("flag_raw_ceiling", "flag_incomplete_items", "same_visit", "vabs_abc_provisional"):
        df[c] = df[c].astype(bool)
    df["log_vB"] = np.log(df.v * df.B)
    df["log_B_over_v"] = np.log(df.B / df.v)
    df["a0_dev"] = (df.a0 - 0.5).abs()
    cols = ["subject", "geoid", "group", "group_vabs", "group_trials"]
    mism = df[df.group_vabs.notna() & (df.group_vabs != df.group)].reindex(columns=cols)
    mism_tr = df[df.group_trials.notna() & (df.group_trials != df.group)].reindex(columns=cols)
    info = {"n_fitted": n_fitted, "dropped_groups": dropped_groups,
            "n_params": len(params), "n_linked_to_geoid": len(params) - len(unlinked),
            "cohort_csv": COHORT_CSV or None,
            "usernames_reassigned_geoid_cohort_vs_crosswalk": geo_reassigned,
            "n_subjects_task_visit_assumed_1": int((~df.task_visit_known.astype(bool)).sum())
            if "task_visit_known" in df else 0,
            "unlinked_subjects": unlinked, "linked_but_no_vabs": no_vabs,
            "n_analysed": len(df), "per_group_analysed": df.group.value_counts().to_dict(),
            "group_label_mismatch_cohort_vs_vabs": mism.to_dict("records"),
            "group_label_mismatch_cohort_vs_trials": mism_tr.to_dict("records"),
            "n_abc_provisional": int(df.vabs_abc_provisional.sum()),
            "n_flag_incomplete_items": int(df.flag_incomplete_items.sum()),
            "n_flag_raw_ceiling": int(df.flag_raw_ceiling.sum()),
            "vabs_visit_match": {"same_visit": int(df.same_visit.sum()),
                                 "nearest_other_visit": int((~df.same_visit).sum()),
                                 "visit_gap_counts": df.visit_gap.value_counts().sort_index().to_dict()}}
    return df, info


# ----------------------------------------------------------------------------- stats
def corr_pair(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float, int]:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < MIN_N:
        return np.nan, np.nan, n
    f = stats.spearmanr if method == "spearman" else stats.pearsonr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = f(x[m], y[m])
    return float(r[0]), float(r[1]), n


def corr_block(df: pd.DataFrame, features: list[str], scope: str) -> pd.DataFrame:
    rows = []
    for method in ("spearman", "pearson"):
        for fe in features:
            for vb in VABS:
                rho, p, n = corr_pair(df[fe].to_numpy(float), df[vb].to_numpy(float), method)
                rows.append({"scope": scope, "method": method, "feature": fe, "vabs": vb,
                             "n": n, "rho": rho, "p": p})
    out = pd.DataFrame(rows)
    # BH-FDR within (scope, method), p_lapse excluded
    for (_, _), idx in out.groupby(["scope", "method"]).groups.items():
        sub = out.loc[idx]
        ok = sub.p.notna() & (sub.feature != "p_lapse")
        out.loc[sub.index[ok], "q_fdr"] = multipletests(sub.p[ok], method="fdr_bh")[1] if ok.any() else np.nan
    return out


def rank_residualise(df: pd.DataFrame, cols: list[str], covariates: pd.DataFrame) -> pd.DataFrame:
    """Rank-transform then regress out covariates -> Spearman partial correlation inputs."""
    X = np.column_stack([np.ones(len(df)), covariates.to_numpy(float)])
    out = {}
    for c in cols:
        y = stats.rankdata(df[c].to_numpy(float))
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out[c] = y - X @ beta
    return pd.DataFrame(out, index=df.index)


def partial_corr(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Spearman partial correlations controlling for group, group+age, group+accuracy."""
    rows = []
    controls = {"group": pd.get_dummies(df.group, drop_first=True)}
    if df.age.notna().sum() >= MIN_N:
        d = df[df.age.notna()]
        controls["group+age"] = pd.get_dummies(d.group, drop_first=True).assign(age=d.age)
    if df.accuracy.notna().sum() >= MIN_N:
        d = df[df.accuracy.notna()]
        controls["group+accuracy"] = (pd.get_dummies(d.group, drop_first=True)
                                      .assign(accuracy=stats.rankdata(d.accuracy)))
    for label, cov in controls.items():
        d = df.loc[cov.index]
        if len(d) < MIN_N + cov.shape[1]:
            continue
        cols = features + list(VABS)
        good = [c for c in cols if d[c].notna().all()]
        res = rank_residualise(d, good, cov)
        k = cov.shape[1]
        for fe in features:
            if label == "group+accuracy" and fe == "accuracy":
                continue
            for vb in VABS:
                if fe not in good or vb not in good:
                    rows.append({"control": label, "feature": fe, "vabs": vb, "n": len(d),
                                 "rho_partial": np.nan, "p": np.nan})
                    continue
                r = np.corrcoef(res[fe], res[vb])[0, 1]
                dof = len(d) - 2 - k
                t = r * np.sqrt(dof / max(1e-12, 1 - r * r))
                p = 2 * stats.t.sf(abs(t), dof) if dof > 0 else np.nan
                rows.append({"control": label, "feature": fe, "vabs": vb, "n": len(d),
                             "rho_partial": r, "p": p})
    out = pd.DataFrame(rows)
    if len(out):
        for _, idx in out.groupby("control").groups.items():
            sub = out.loc[idx]
            ok = sub.p.notna() & (sub.feature != "p_lapse")
            if ok.any():
                out.loc[sub.index[ok], "q_fdr"] = multipletests(sub.p[ok], method="fdr_bh")[1]
    return out


def posterior_rho(df: pd.DataFrame) -> pd.DataFrame:
    """Pooled Spearman rho over draws from each subject's Normal(mean, sd), clipped to support."""
    rng = np.random.default_rng(SEED)
    rows = []
    bounds = {"a0": (1e-3, 1 - 1e-3), "v": (1e-6, None), "B": (1e-6, None), "tau": (1e-6, 1 - 1e-6),
              "p_lapse": (1e-6, 1 - 1e-6), "w_corr": (None, None), "w_err": (None, None)}
    if len(df) < MIN_N:
        return pd.DataFrame(rows)
    draws = {}
    for p in PARAMS:
        z = rng.standard_normal((N_DRAWS, len(df)))
        x = df[p].to_numpy(float)[None, :] + df[f"{p}_sd"].to_numpy(float)[None, :] * z
        lo, hi = bounds[p]
        draws[p] = np.clip(x, lo if lo is not None else -np.inf, hi if hi is not None else np.inf)
    draws["log_vB"] = np.log(draws["v"] * draws["B"])
    draws["log_B_over_v"] = np.log(draws["B"] / draws["v"])
    draws["a0_dev"] = np.abs(draws["a0"] - 0.5)
    for fe, mat in draws.items():
        for vb in VABS:
            y = df[vb].to_numpy(float)
            m = np.isfinite(y)
            if m.sum() < MIN_N:
                continue
            ry = stats.rankdata(y[m])
            rx = np.apply_along_axis(stats.rankdata, 1, mat[:, m])
            rho = np.array([np.corrcoef(rx[i], ry)[0, 1] for i in range(N_DRAWS)])
            rows.append({"feature": fe, "vabs": vb, "n": int(m.sum()),
                         "rho_point": corr_pair(df[fe].to_numpy(float), y, "spearman")[0],
                         "rho_median": np.median(rho), "rho_lo95": np.quantile(rho, .025),
                         "rho_hi95": np.quantile(rho, .975),
                         "p_direction": max((rho > 0).mean(), (rho < 0).mean())})
    return pd.DataFrame(rows)


def full_matrix(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Spearman rho / p / n for every pair among `cols` (features and VABS scores together)."""
    k = len(cols)
    rho = pd.DataFrame(np.eye(k), index=cols, columns=cols)
    pv = pd.DataFrame(np.zeros((k, k)), index=cols, columns=cols)
    nn = pd.DataFrame(np.zeros((k, k), dtype=int), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if j < i:
                continue
            r, p, n = corr_pair(df[a].to_numpy(float), df[b].to_numpy(float), "spearman")
            rho.iloc[i, j] = rho.iloc[j, i] = 1.0 if i == j else r
            pv.iloc[i, j] = pv.iloc[j, i] = 0.0 if i == j else p
            nn.iloc[i, j] = nn.iloc[j, i] = n
    return rho, pv, nn


def fig_full_matrix(rho: pd.DataFrame, pv: pd.DataFrame, path: str, n: int, split: int):
    """Lower-triangle heatmap of the full metric x metric matrix; VABS block marked off."""
    cols = list(rho.columns)
    k = len(cols)
    m = rho.to_numpy(float).copy()
    m[np.triu_indices(k, 0)] = np.nan
    cmap = DIVERGING.copy()
    cmap.set_bad(SURFACE)
    fig, ax = plt.subplots(figsize=(0.62 * k + 3.0, 0.62 * k + 2.2), facecolor=SURFACE)
    im = ax.imshow(m, cmap=cmap, vmin=-1, vmax=1)
    lab = [FEATURE_LABEL.get(c, VABS.get(c, c)) for c in cols]
    ax.set_xticks(range(k), lab, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticks(range(k), lab, fontsize=7.5)
    for i in range(k):
        for j in range(i + 1):
            if i == j:
                continue
            v = m[i, j]
            if not np.isfinite(v):
                continue
            star = "*" if pv.iloc[i, j] < .05 else ""
            ax.text(j, i, f"{v:+.2f}{star}".replace("0.", "."), ha="center", va="center",
                    fontsize=6.4, color=INK if abs(v) < .6 else "#ffffff")
    ax.axhline(split - 0.5, color=MUTED, lw=1.2)
    ax.axvline(split - 0.5, color=MUTED, lw=1.2)
    ax.tick_params(length=0, colors=INK2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Spearman rho", color=INK2, fontsize=8)
    cb.ax.tick_params(colors=INK2, labelsize=7)
    cb.outline.set_visible(False)
    ax.set_title(f"Task, model and Vineland-3 metrics: pairwise Spearman correlations (n = {n})\n"
                 f"* p < .05 uncorrected. Lines separate the {split} task/model metrics from the "
                 f"{k - split} clinical scores.", fontsize=9.5, color=INK, loc="left", pad=12)
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(path + ".svg", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- figures
def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)


def heatmap(ax, mat: pd.DataFrame, qmat: pd.DataFrame | None, nmat: pd.DataFrame, title: str,
            row_labels: bool = True):
    im = ax.imshow(mat.to_numpy(float), cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(mat.shape[1]), [VABS[c] for c in mat.columns], rotation=30, ha="right")
    ax.set_yticks(range(mat.shape[0]), [FEATURE_LABEL.get(r, r) for r in mat.index] if row_labels else [])
    for i, r in enumerate(mat.index):
        for j, c in enumerate(mat.columns):
            val = mat.iloc[i, j]
            if not np.isfinite(val):
                ax.text(j, i, f"n={int(nmat.iloc[i, j])}", ha="center", va="center", fontsize=7, color=MUTED)
                continue
            star = ""
            if qmat is not None and np.isfinite(qmat.iloc[i, j]):
                star = "**" if qmat.iloc[i, j] < .01 else "*" if qmat.iloc[i, j] < .05 else ""
            ax.text(j, i, f"{val:+.2f}{star}", ha="center", va="center", fontsize=8,
                    color=INK if abs(val) < .6 else "#ffffff")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.tick_params(length=0, colors=INK2, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def fig_heatmaps(long: pd.DataFrame, features: list[str], scopes: list[str], path: str, ncol: int):
    n = len(scopes)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n + 1.2, 0.42 * len(features) + 1.8),
                             squeeze=False, facecolor=SURFACE)
    im = None
    for k, (ax, sc) in enumerate(zip(axes[0], scopes)):
        d = long[(long.scope == sc) & (long.method == "spearman")]
        mat = d.pivot(index="feature", columns="vabs", values="rho").reindex(index=features, columns=list(VABS))
        q = d.pivot(index="feature", columns="vabs", values="q_fdr").reindex_like(mat)
        nn = d.pivot(index="feature", columns="vabs", values="n").reindex_like(mat)
        nmax = int(np.nanmax(nn.to_numpy(float))) if nn.notna().any().any() else 0
        im = heatmap(ax, mat, q, nn, f"{sc}  (n = {nmax})", row_labels=(k == 0))
    fig.subplots_adjust(wspace=0.08)
    if im is not None:
        cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.02)
        cb.set_label("Spearman rho", color=INK2, fontsize=8)
        cb.ax.tick_params(colors=INK2, labelsize=7)
        cb.outline.set_visible(False)
    fig.suptitle("Vineland-3 standard scores vs DDM parameters and task behaviour\n"
                 "* q<.05, ** q<.01 (BH-FDR within panel, p_lapse excluded)", fontsize=9, color=INK2, x=0.01, ha="left")
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(path + ".svg", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def fig_scatter(df: pd.DataFrame, long: pd.DataFrame, features: list[str], path: str):
    ncol = 4
    nrow = int(np.ceil(len(features) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.7 * nrow), facecolor=SURFACE)
    axes = axes.ravel()
    pooled = long[(long.scope == "pooled") & (long.method == "spearman") & (long.vabs == "vabs_abc")].set_index("feature")
    for ax, fe in zip(axes, features):
        _style(ax)
        for g in GROUP_ORDER:
            d = df[df.group == g]
            if len(d) == 0:
                continue
            ax.scatter(d[fe], d.vabs_abc, s=28, color=GROUP_COLOR[g], edgecolor=SURFACE, linewidth=0.8,
                       alpha=0.9, label=f"{g} (n={len(d)})")
        m = df[[fe, "vabs_abc"]].dropna()
        if len(m) >= MIN_N:
            lo = stats.theilslopes(m.vabs_abc, m[fe])
            xs = np.array([m[fe].min(), m[fe].max()])
            ax.plot(xs, lo[1] + lo[0] * xs, color=INK2, lw=1.5, alpha=0.7)
        r = pooled.loc[fe] if fe in pooled.index else None
        sub = (f"rho = {r.rho:+.2f}, p = {r.p:.3f}" if r is not None and np.isfinite(r.rho)
               else f"n = {len(m)} < MIN_N")
        ax.set_title(f"{FEATURE_LABEL.get(fe, fe)}\n{sub}", fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("")
        ax.grid(True, color="#e6e5e1", lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[len(features):]:
        ax.axis("off")
    for i in range(0, len(features), ncol):
        axes[i].set_ylabel("VABS ABC", color=INK2, fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", frameon=False, fontsize=8, ncol=3)
    fig.suptitle("Vineland-3 Adaptive Behavior Composite vs each feature (Theil-Sen line, pooled Spearman)",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(path + ".svg", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    df, info = load_subjects()
    print(f"linked to GEO id: {info['n_linked_to_geoid']} / {info['n_params']}; "
          f"with VABS: {info['n_analysed']}  {info['per_group_analysed']}")
    if info["group_label_mismatch_cohort_vs_vabs"]:
        print("WARNING group label differs between cohort and VABS export for:",
              info["group_label_mismatch_cohort_vs_vabs"])
    df.to_csv(os.path.join(OUTDIR, "subjects_merged.csv"), index=False)

    features = PARAMS[:-1] + list(DERIVED) + ["p_lapse"] + BEHAV

    allcols = features + list(VABS) + (["age"] if df.age.notna().sum() >= MIN_N else [])
    rho_f, p_f, n_f = full_matrix(df, allcols)
    rho_f.to_csv(os.path.join(OUTDIR, "corr_matrix_full.csv"))
    p_f.to_csv(os.path.join(OUTDIR, "corr_matrix_full_pvalues.csv"))
    fig_full_matrix(rho_f, p_f, os.path.join(OUTDIR, "fig_corr_matrix_full"),
                    int(np.nanmax(n_f.to_numpy())), len(features))

    blocks = [corr_block(df, features, "pooled")]
    scopes = ["pooled"]
    for g in GROUP_ORDER:
        d = df[df.group == g]
        if len(d) >= MIN_N:
            blocks.append(corr_block(d, features, g))
            scopes.append(g)
    sv = df[df.same_visit]
    if len(sv) >= MIN_N:
        blocks.append(corr_block(sv, features, "same_visit"))
    nc = df[~df.flag_raw_ceiling]
    if len(nc) >= MIN_N:
        blocks.append(corr_block(nc, features, "no_raw_ceiling"))
    long = pd.concat(blocks, ignore_index=True)
    long.to_csv(os.path.join(OUTDIR, "corr_long.csv"), index=False)
    for sc in scopes + ["same_visit", "no_raw_ceiling"]:
        d = long[(long.scope == sc) & (long.method == "spearman")]
        if d.empty:
            continue
        d.pivot(index="feature", columns="vabs", values="rho").reindex(index=features).to_csv(
            os.path.join(OUTDIR, f"corr_matrix_{sc}.csv"))

    pc = partial_corr(df, features) if len(df) >= MIN_N else pd.DataFrame()
    pc.to_csv(os.path.join(OUTDIR, "partial_corr.csv"), index=False)
    pr = posterior_rho(df)
    pr.to_csv(os.path.join(OUTDIR, "posterior_rho.csv"), index=False)

    fig_heatmaps(long, features, ["pooled"], os.path.join(OUTDIR, "fig_heatmap_pooled"), 1)
    if len(scopes) > 1:
        fig_heatmaps(long, features, scopes[1:], os.path.join(OUTDIR, "fig_heatmap_by_group"), len(scopes) - 1)
    fig_scatter(df, long, PARAMS[:-1] + list(DERIVED) + ["accuracy", "median_rt", "rt_cv", "p_rep_error"],
                os.path.join(OUTDIR, "fig_scatter_abc"))

    # ABC correlations alongside the group and group+accuracy partials
    head = (long[(long.scope == "pooled") & (long.method == "spearman") & (long.vabs == "vabs_abc")]
            [["feature", "n", "rho", "p", "q_fdr"]]
            .rename(columns={"rho": "rho_abc", "p": "p_abc", "q_fdr": "q_abc"}))
    if len(pc):
        for lab, suf in (("group", "_ctrl_group"), ("group+accuracy", "_ctrl_group_acc")):
            b = (pc[(pc.control == lab) & (pc.vabs == "vabs_abc")]
                 [["feature", "rho_partial", "p"]]
                 .rename(columns={"rho_partial": f"rho{suf}", "p": f"p{suf}"}))
            head = head.merge(b, on="feature", how="left")
    head = head.reindex(head.rho_abc.abs().sort_values(ascending=False).index)
    head.to_csv(os.path.join(OUTDIR, "headline_vabs.csv"), index=False)

    manifest = {"script": os.path.relpath(__file__, ROOT), "run": datetime.now().isoformat(timespec="seconds"),
                "inputs": [file_record(p, r) for p, r in
                           ((VABS_CSV, "vabs"), (CROSSWALK, "crosswalk"), (PARAMS_CSV, "params"), (BEHAV_CSV, "behaviour"))
                           + (((COHORT_CSV, "cohort"),) if COHORT_CSV else ())],
                "settings": {"MIN_N": MIN_N, "N_DRAWS": N_DRAWS, "vabs_visit": "nearest to any task visit (ties -> earlier)",
                             "groups": GROUPS,
                             "abc": "vabs_abc_std, falling back to vabs_abc_std_provisional",
                             "fdr": "BH within (scope, method); p_lapse excluded from the family"},
                "cohort": info, "scopes_with_enough_n": scopes,
                "caveats": ["p_lapse is unrecoverable in humans (negative common-test R^2); do not interpret",
                            "pooled correlations can be driven by group differences -> see partial_corr.csv",
                            "params are stage-1 posterior means; posterior_rho.csv propagates their sd",
                            "v and log(v*B) correlate ~0.6 with raw accuracy, so the group+accuracy "
                            "control is over-control for them; it is the right test for the history stats",
                            "p_rep_error is estimated from 10-71 error pairs per subject and n_pairs_error "
                            "is almost perfectly negatively correlated with accuracy (rho -1.00)",
                            "PMS n<10: per-group PMS correlations are unstable, do not report them alone"]}
    with open(os.path.join(OUTDIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    if len(df) >= MIN_N:
        print(head.round(3).to_string(index=False))
    else:
        print(f"only {len(df)} linked subjects (< MIN_N={MIN_N}): tables written, statistics skipped")
    print(f"wrote {OUTDIR}/")


if __name__ == "__main__":
    main()
