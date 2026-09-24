"""Behavioural group differences (accuracy, RT, side bias) at trial, unit and subject level.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/behaviour_observed.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

OUTDIR = os.environ.get("OUTDIR", "hierarchical/behaviour_vs_params")
MARM_CSV = os.environ.get(
    "MARM_CSV", "/projectnb/ssmsvi/rsenne/data_marmoset/marmoset_data.csv.gz"
)
HUMAN_CSV = os.environ.get("HUMAN_CSV", "ALLspecies_trials_FINAL.csv.gz")
MARM_UNITS = os.environ.get("MARM_UNITS", "group_outputs_sessions_v2ann2/all_sessions.csv")
HUMAN_UNITS = os.environ.get("HUMAN_UNITS", "group_outputs_humans_v2ann/all_subjects.csv")

STATS = ["accuracy", "mean_rt", "sd_rt", "mean_log_rt", "p_right", "bias_mag"]


def marmoset_trials() -> pd.DataFrame:
    """Trials of exactly the sessions stage 1 fit (join on animal/stage/session)."""
    units = pd.read_csv(MARM_UNITS)
    keep = set(zip(units.animal, units.stage, units.session_datetime))
    df = pd.read_csv(MARM_CSV, compression="infer",
                     usecols=["name", "group", "stage", "session_datetime",
                              "choice", "rt", "correct_side"])
    df = df.rename(columns={"name": "animal"})
    key = list(zip(df.animal, df.stage, df.session_datetime))
    df = df[[k in keep for k in key]].copy()
    df["correct"] = (df.choice == df.correct_side).astype(float)
    df["rt"] = df.rt.astype(float)
    df = df[np.isfinite(df.rt) & (df.rt > 0)].copy()
    df["log_rt"] = np.log(df.rt)
    df["chose_right"] = (df.choice == "right").astype(float)
    df["unit"] = df.animal + "|" + df.stage + "|" + df.session_datetime
    return df


def human_trials() -> pd.DataFrame:
    """Trials of exactly the subjects stage 1 fit, with the loader's own filters."""
    from sbi_for_diffusion_models.load_human import derive_stage_cat

    units = pd.read_csv(HUMAN_UNITS)
    keep = set(units.subject.astype(str))
    grp = dict(zip(units.subject.astype(str), units.group))
    df = pd.read_csv(HUMAN_CSV, compression="infer", low_memory=False)
    df = df[df.specie == "Human"].copy()
    df["name"] = df.name.astype(str)
    df = df[df.name.isin(keep)].copy()
    out = []
    for subj, g in df.groupby("name", sort=False):
        g = g.sort_values("trial", kind="mergesort", na_position="last").reset_index(drop=True)
        if "stage_cat" not in g.columns or g["stage_cat"].isna().all():
            g["stage_cat"] = derive_stage_cat(g)
        g = g[g.stage_cat == "test"]
        g = g[g.outcome != "omission"]
        g = g.dropna(subset=["rt", "choice", "correct_side", "flashes_left", "flashes_right"])
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    df["correct"] = (df.choice == df.correct_side).astype(float)
    df["rt"] = df.rt.astype(float)
    df = df[np.isfinite(df.rt) & (df.rt > 0)].copy()
    df["log_rt"] = np.log(df.rt)
    df["chose_right"] = (df.choice == "right").astype(float)
    df["group"] = df.name.map(grp)
    df["unit"] = df.name
    df["animal"] = df.name
    return df


def per_unit(df: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    g = df.groupby("unit")
    out = pd.DataFrame({
        "n_trials": g.size(),
        "accuracy": g.correct.mean(),
        "mean_rt": g.rt.mean(),
        "sd_rt": g.rt.std(),
        "mean_log_rt": g.log_rt.mean(),
        "p_right": g.chose_right.mean(),
    })
    out["bias_mag"] = (out.p_right - 0.5).abs()
    meta = df.groupby("unit")[extra].first()
    return out.join(meta).reset_index()


def _welch(a: np.ndarray, b: np.ndarray) -> dict:
    """Welch t-test of b - a, with pooled-SD d."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return dict(n_ref=len(a), n_grp=len(b), delta=np.nan, se=np.nan,
                    t=np.nan, p=np.nan, d=np.nan, lo95=np.nan, hi95=np.nan)
    t, p = stats.ttest_ind(b, a, equal_var=False)
    delta = b.mean() - a.mean()
    se = np.sqrt(b.var(ddof=1) / len(b) + a.var(ddof=1) / len(a))
    df = (se ** 4) / (
        (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1)
        + (a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1)
    )
    crit = stats.t.ppf(0.975, df)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                 / (len(a) + len(b) - 2))
    return dict(n_ref=len(a), n_grp=len(b), delta=float(delta), se=float(se),
                t=float(t), p=float(p), d=float(delta / sp) if sp > 0 else np.nan,
                lo95=float(delta - crit * se), hi95=float(delta + crit * se))


def _cluster_test(unit_df: pd.DataFrame, stat: str, ref: str, grp: str,
                  cluster: str) -> dict:
    """Unit-level difference with a cluster-robust SE on `cluster` (animal)."""
    d = unit_df[unit_df.group.isin([ref, grp])].dropna(subset=[stat])
    if d.empty:
        return dict(delta=np.nan, se=np.nan, p=np.nan, n_clusters=np.nan)
    y = d[stat].to_numpy(float)
    x = (d.group.to_numpy() == grp).astype(float)
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((2, 2))
    codes = d[cluster].to_numpy()
    for c in np.unique(codes):
        m = codes == c
        u = X[m].T @ resid[m]
        meat += np.outer(u, u)
    G = len(np.unique(codes))
    n, k = X.shape
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V = XtX_inv @ (scale * meat) @ XtX_inv
    se = float(np.sqrt(V[1, 1]))
    tval = beta[1] / se if se > 0 else np.nan
    p = float(2 * stats.t.sf(abs(tval), max(G - 2, 1))) if np.isfinite(tval) else np.nan
    return dict(delta=float(beta[1]), se=se, p=p, n_clusters=int(G))


def run_species(name: str, trials: pd.DataFrame, units: pd.DataFrame,
                ref: str, groups: list[str], stage_col: str | None) -> pd.DataFrame:
    rows = []
    stage_iter = ([(None, trials, units)] if stage_col is None else
                  [(s, trials[trials[stage_col] == s], units[units[stage_col] == s])
                   for s in sorted(units[stage_col].unique())]
                  + [("POOLED", trials, units)])
    for stage, tr, un in stage_iter:
        for grp in groups:
            for stat in STATS:
                # trial level
                if stat in ("accuracy", "mean_rt", "mean_log_rt", "p_right"):
                    col = {"accuracy": "correct", "mean_rt": "rt",
                           "mean_log_rt": "log_rt", "p_right": "chose_right"}[stat]
                    a = tr.loc[tr.group == ref, col].to_numpy(float)
                    b = tr.loc[tr.group == grp, col].to_numpy(float)
                    r = _welch(a, b)
                    rows.append(dict(species=name, stage=stage, statistic=stat,
                                     level="trial", group=grp, reference=ref, **r))
                # unit level
                r = _welch(un.loc[un.group == ref, stat], un.loc[un.group == grp, stat])
                rows.append(dict(species=name, stage=stage, statistic=stat,
                                 level="unit", group=grp, reference=ref, **r))
                # subject level (animal means)
                sub = (un[un.group.isin([ref, grp])]
                       .groupby(["animal", "group"], as_index=False)[stat].mean())
                r = _welch(sub.loc[sub.group == ref, stat], sub.loc[sub.group == grp, stat])
                rows.append(dict(species=name, stage=stage, statistic=stat,
                                 level="subject", group=grp, reference=ref, **r))
                # unit level, cluster-robust SE on animal
                if un.animal.nunique() < len(un):
                    cr = _cluster_test(un, stat, ref, grp, "animal")
                    rows.append(dict(species=name, stage=stage, statistic=stat,
                                     level="unit_cluster", group=grp, reference=ref,
                                     n_ref=int((un.group == ref).sum()),
                                     n_grp=int((un.group == grp).sum()), **cr))
    return pd.DataFrame(rows)


def dispersion_tests(units: pd.DataFrame, ref: str, groups: list[str],
                     stage_col: str | None) -> pd.DataFrame:
    """Group differences in within-animal SD across sessions (per stage, averaged per animal)."""
    rows = []
    if stage_col is None:
        return pd.DataFrame(rows)
    for stat in STATS:
        d = (units.groupby(["animal", "group", stage_col])[stat]
             .agg(["std", "size"]).reset_index())
        d = d[d["size"] >= 3]
        per_animal = d.groupby(["animal", "group"], as_index=False)["std"].mean()
        for grp in groups:
            r = _welch(per_animal.loc[per_animal.group == ref, "std"],
                       per_animal.loc[per_animal.group == grp, "std"])
            rows.append(dict(statistic=stat, quantity="within_animal_sd_across_sessions",
                             group=grp, reference=ref, **r))
    return pd.DataFrame(rows)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)

    mt = marmoset_trials()
    mu = per_unit(mt, ["animal", "group", "stage"])
    mu.to_csv(os.path.join(OUTDIR, "behaviour_units_marmoset.csv"), index=False)
    print(f"marmoset: {len(mt)} trials, {len(mu)} sessions, {mu.animal.nunique()} animals")

    ht = human_trials()
    hu = per_unit(ht, ["animal", "group"])
    hu.to_csv(os.path.join(OUTDIR, "behaviour_units_human.csv"), index=False)
    print(f"human: {len(ht)} trials, {len(hu)} subjects")

    res = pd.concat([
        run_species("marmoset", mt, mu, "WT", ["Shank3"], "stage"),
        run_species("human", ht, hu, "TD", ["ASD", "PMS"], None),
    ], ignore_index=True)
    res.to_csv(os.path.join(OUTDIR, "behaviour_group_tests.csv"), index=False)
    disp = dispersion_tests(mu, "WT", ["Shank3"], "stage")
    disp.insert(0, "species", "marmoset")
    disp.to_csv(os.path.join(OUTDIR, "behaviour_dispersion_tests.csv"), index=False)
    print(f"wrote {OUTDIR}/behaviour_dispersion_tests.csv  ({len(disp)} rows)")
    print(f"wrote {OUTDIR}/behaviour_group_tests.csv  ({len(res)} rows)")


if __name__ == "__main__":
    main()
