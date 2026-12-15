#!/usr/bin/env python
"""Per-subject behavioural figures and group tests, one species at a time.

Writes <out>/<species>_behaviour.{png,svg,pdf} plus caption, tests, descriptives,
per-subject and manifest files.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/behaviour_figures.py --species marmoset
  PYTHONPATH=src .venv/bin/python scripts/behaviour_figures.py --species mouse
  PYTHONPATH=src .venv/bin/python scripts/behaviour_figures.py --species human
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ---- palette / style (same as scripts/model_param_figures.py) ----
SURFACE = "#ffffff"
INK = "#000000"
AXIS = "#000000"
OKABE_ITO = {
    "gray": "#4d4d4d", "orange": "#e69f00", "blue": "#0072b2",
    "skyblue": "#56b4e9", "green": "#009e73", "vermillion": "#d55e00",
    "purple": "#cc79a7",
}
GROUP_COLOR = {
    "WT": OKABE_ITO["gray"],
    "TD": OKABE_ITO["gray"],
    "ASD": OKABE_ITO["orange"],
    "PMS": OKABE_ITO["blue"],
    "Shank3": OKABE_ITO["blue"],
    "SHANK3-HOM": OKABE_ITO["blue"],
    "SHANK3-HET": OKABE_ITO["skyblue"],
}
PANEL_LETTERS = "ABCDEFGH"

# ---- measures ----
MEASURES = ["accuracy", "median_rt", "rt_cv",
            "p_rep_correct", "p_rep_error"]
MEASURE_LABEL = {
    "accuracy": "P(correct)",
    "median_rt": "median RT (s)",
    "rt_cv": "RT SD / mean",
    "p_rep_correct": "P(repeat)",
    "p_rep_error": "P(repeat)",
}
MEASURE_TITLE = {
    "accuracy": "Accuracy",
    "median_rt": "Median RT",
    "rt_cv": "RT variability",
    "p_rep_correct": "Repeat after correct",
    "p_rep_error": "Repeat after error",
}
# where each measure sits in the 2x4 grid
MEASURE_SLOT = {"accuracy": 0, "median_rt": 1, "rt_cv": 2,
                "p_rep_correct": 5, "p_rep_error": 6}
TRAJ_SLOT = 7
PSYCHO_SLOT = 3
RTDIST_SLOT = 4

SPECIES_GROUPS = {
    "marmoset": (["WT", "Shank3"], {"WT": "WT", "Shank3": "Shank3"}),
    "mouse": (["WT", "SHANK3-HET", "SHANK3-HOM"],
              {"WT": "WT", "SHANK3-HET": "HET", "SHANK3-HOM": "HOM"}),
    "human": (["TD", "ASD", "PMS"], {"TD": "TD", "ASD": "ASD", "PMS": "PMS"}),
}
# expected per-group n, asserted in main()
EXPECT_N = {
    "marmoset": {"WT": 32, "Shank3": 14},
    "mouse": {"WT": 29, "SHANK3-HET": 14, "SHANK3-HOM": 19},
    "human": {"TD": 51, "ASD": 107, "PMS": 9},
}
DEFAULT_CSV = {
    "marmoset": "ALLspecies_trials_FINAL.csv",
    "mouse": "mouse_cohort_62.csv",
    "human": "human_cohort_geode_171.csv",
}
# pulse timescale, per species (run_config SPECIES presets)
PULSE_INTERVAL = {"marmoset": 0.25, "human": 0.25, "mouse": 0.10}
N_BINS_TOTAL = {"marmoset": 40, "human": 40, "mouse": 50}
CONDITION_LABEL = {
    "marmoset": "randomProb",
    "mouse": "80-20",
    "human": "test trials",
}

STR_COLS = {"flashes_left": str, "flashes_right": str}

# psychometric bin edges on fraction of evidence pointing right
EVID_EDGES = np.array([-1e-9, 0.20, 0.32, 0.44, 0.56, 0.68, 0.80, 1.0 + 1e-9])
# a subject enters a bin with >= MIN_TRIALS trials; a bin is drawn when at least
# max(MIN_SUBJECTS, MIN_GROUP_FRACTION * group size) subjects enter it
MIN_TRIALS_PER_EVID_BIN = 5
MIN_SUBJECTS_PER_EVID_BIN = 3
MIN_GROUP_FRACTION_PER_EVID_BIN = 0.5


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---- loading ----
def _seen_counts(flashes: pd.Series, n_seen: np.ndarray) -> np.ndarray:
    """Number of '1's in the first `n_seen` characters of each flash string."""
    out = np.full(len(flashes), np.nan)
    for i, (s, n) in enumerate(zip(flashes.to_numpy(), n_seen)):
        if isinstance(s, str) and np.isfinite(n):
            out[i] = s[: int(n)].count("1")
    return out


def _finish(df: pd.DataFrame, species: str, notes: dict) -> pd.DataFrame:
    """Derived columns and realised-evidence fraction; returns (analysed trials, omission frame)."""
    interval = PULSE_INTERVAL[species]
    df["rt"] = pd.to_numeric(df["rt"], errors="coerce")
    df["is_omission"] = (df["outcome"].astype(str) == "omission") | \
                        (df["choice"].astype(str) == "omission")
    notes["n_trials_raw"] = int(len(df))
    notes["n_omissions"] = int(df.is_omission.sum())

    keep = (~df.is_omission) & np.isfinite(df.rt) & (df.rt > 0)
    notes["n_dropped_bad_rt"] = int(((~df.is_omission) & ~keep).sum())
    omis = df[["subject", "group", "is_omission"]].copy()

    d = df[keep].copy()
    d["correct"] = (d["outcome"].astype(str) == "correct").astype(float)
    d["chose_right"] = (d["choice"].astype(str) == "right").astype(float)

    # realised (RT-truncated) evidence actually seen before the response
    n_seen = np.floor(d.rt.to_numpy() / interval)
    n_seen = np.clip(n_seen, 0, N_BINS_TOTAL[species])
    sl = _seen_counts(d["flashes_left"], n_seen)
    sr = _seen_counts(d["flashes_right"], n_seen)
    tot = sl + sr
    with np.errstate(invalid="ignore", divide="ignore"):
        d["evid_seen"] = np.where(tot > 0, sr / tot, np.nan)
    d["n_flash_seen"] = tot
    notes["n_missing_flash_strings"] = int(pd.isna(d["flashes_left"]).sum())
    return d, omis


def load_marmoset(csv: str, notes: dict) -> pd.DataFrame:
    """randomProb trials of every QC-passing marmoset that ran the condition."""
    parts = []
    for c in pd.read_csv(csv, dtype=STR_COLS, chunksize=2_000_000, low_memory=False):
        parts.append(c[(c["specie"] == "Marmoset") & (c["stage"] == "randomProb")
                       & c["passes_our_acc_trial_QC"].astype(bool)])
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={"name": "subject"})
    df["session"] = df.subject.astype(str) + "|" + df.session_datetime.astype(str)
    d, omis = _finish(df, "marmoset", notes)
    # nominal difficulty: numflashright / 40
    d["evid_nominal"] = d.numflashright.astype(float) / float(N_BINS_TOTAL["marmoset"])
    return d, omis


def load_mouse(csv: str, notes: dict) -> pd.DataFrame:
    """80-20 trials of the QC-filtered 62-mouse cohort."""
    df = pd.read_csv(csv, dtype=STR_COLS, low_memory=False)
    df = df[df["stage_cat"].astype(str) == "80-20"].copy()
    df = df.rename(columns={"name": "subject"})
    df["session"] = df.subject.astype(str) + "|" + df.session_datetime.astype(str)
    d, omis = _finish(df, "mouse", notes)
    # 80-20 has a single fixed p_success, so no nominal per-trial difficulty
    d["evid_nominal"] = np.nan
    return d, omis


def _repair_human_trial_index(df: pd.DataFrame, notes: dict) -> pd.DataFrame:
    """Per (subject, session): if `trial` is entirely NaN, use row order as the trial index.

    Exits if `trial` is partly missing or not monotonic in file order.
    """
    n_fallback = 0
    out = []
    for (subj, _sess), g in df.groupby(["subject", "session"], sort=False):
        t = pd.to_numeric(g["trial"], errors="coerce")
        if t.notna().all():
            if not t.is_monotonic_increasing:
                raise SystemExit(
                    f"human {subj}: `trial` is not monotonic in file order, so "
                    "file order cannot be used as presentation order")
        elif t.isna().all():
            t = pd.Series(np.arange(1, len(g) + 1, dtype=float), index=g.index)
            n_fallback += 1
        else:
            raise SystemExit(
                f"human {subj}: `trial` is PARTLY missing ({t.isna().sum()} of "
                f"{len(g)}); the row-order fallback is only safe when it is "
                "all-or-nothing per subject")
        out.append(g.assign(trial=t))
    notes["n_human_subjects_trial_index_from_row_order"] = n_fallback
    return pd.concat(out)


def load_human(csv: str, notes: dict) -> pd.DataFrame:
    """Test trials only; the leading 90/10 orientation block is dropped."""
    from sbi_for_diffusion_models.load_human import derive_stage_cat

    df = pd.read_csv(csv, dtype=STR_COLS, low_memory=False)
    df = df[df["specie"] == "Human"].copy()
    df["name"] = df.name.astype(str)
    # pooled cohorts carry one `session_id` per visit
    if "session_id" not in df.columns:
        df["session_id"] = df["name"]
    out = []
    for _, g in df.groupby(["name", "session_id"], sort=False):
        g = g.sort_values("trial", kind="mergesort", na_position="last")
        if "stage_cat" not in g.columns or g["stage_cat"].isna().all():
            g = g.assign(stage_cat=derive_stage_cat(g))
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    notes["n_training_trials_dropped"] = int((df.stage_cat == "training").sum())
    df = df[df.stage_cat == "test"].copy()
    df = df.rename(columns={"name": "subject"})
    df["session"] = df.session_id.astype(str)
    df = _repair_human_trial_index(df, notes)
    d, omis = _finish(df, "human", notes)
    d["evid_nominal"] = pd.to_numeric(d.probflashright, errors="coerce")
    return d, omis


LOADERS = {"marmoset": load_marmoset, "mouse": load_mouse, "human": load_human}


# ---- per-subject measures ----
def history_per_subject(d: pd.DataFrame) -> pd.DataFrame:
    """P(repeat previous choice) after a correct / after an error trial.

    Uses only within-session pairs whose `trial` differs by 1; counts are pooled per subject.
    """
    rows = []
    for (subj, sess), g in d.sort_values(["subject", "session", "trial"]).groupby(
            ["subject", "session"], sort=False):
        t = g.trial.to_numpy(float)
        ch = g.chose_right.to_numpy()
        co = g.correct.to_numpy()
        if len(t) < 2:
            continue
        adj = (t[1:] - t[:-1]) == 1
        rep = (ch[1:] == ch[:-1]) & adj
        prev_corr = co[:-1]
        for lab, mask in (("correct", adj & (prev_corr == 1)),
                          ("error", adj & (prev_corr == 0))):
            rows.append(dict(subject=subj, session=sess, cond=lab,
                             n_pairs=int(mask.sum()), n_rep=int(rep[mask].sum())))
    h = pd.DataFrame(rows)
    agg = h.groupby(["subject", "cond"])[["n_pairs", "n_rep"]].sum().reset_index()
    agg["p"] = agg.n_rep / agg.n_pairs.replace(0, np.nan)
    wide = agg.pivot(index="subject", columns="cond", values="p")
    npairs = agg.pivot(index="subject", columns="cond", values="n_pairs")
    out = pd.DataFrame({
        "p_rep_correct": wide.get("correct"),
        "p_rep_error": wide.get("error"),
        "n_pairs_correct": npairs.get("correct"),
        "n_pairs_error": npairs.get("error"),
    })
    out["reset"] = out.p_rep_correct - out.p_rep_error
    return out.reset_index()


def per_subject_table(d: pd.DataFrame, omis: pd.DataFrame,
                      notes: dict | None = None) -> pd.DataFrame:
    g = d.groupby("subject")
    tab = pd.DataFrame({
        "group": g.group.first(),
        "n_sessions": g.session.nunique(),
        "n_trials": g.size(),
        "accuracy": g.correct.mean(),
        "median_rt": g.rt.median(),
        "mean_rt": g.rt.mean(),
        "rt_sd": g.rt.std(ddof=1),
        "rt_iqr": g.rt.quantile(0.75) - g.rt.quantile(0.25),
        "p_right": g.chose_right.mean(),
        # NaN where there is no nominal difficulty (mouse)
        "mean_abs_evidence": (d.evid_nominal - 0.5).abs().groupby(d.subject).mean(),
    })
    tab["rt_cv"] = tab.rt_sd / tab.mean_rt
    om = omis.groupby("subject").is_omission.agg(["mean", "sum", "size"])
    tab["omission_rate"] = om["mean"]
    tab["n_omissions"] = om["sum"]
    tab = tab.join(history_per_subject(d).set_index("subject"))
    # report subjects with no usable consecutive pairs
    nopair = tab.index[(tab.n_pairs_correct.fillna(0) == 0)
                       | (tab.n_pairs_error.fillna(0) == 0)].tolist()
    if nopair:
        print(f"  WARNING: {len(nopair)} subject(s) contribute no usable "
              f"consecutive trial pairs and are absent from the history "
              f"panels: {nopair[:10]}{' ...' if len(nopair) > 10 else ''}")
    if notes is not None:
        notes["n_subjects_without_trial_pairs"] = int(len(nopair))
        notes["subjects_without_trial_pairs"] = nopair
    return tab.reset_index()


# ---- curves ----
def psychometric_curve(d: pd.DataFrame, col: str, groups: list[str]) -> pd.DataFrame:
    """Per-subject P(right) in each evidence bin -> group mean +/- SEM."""
    sub = d[[ "subject", "group", col, "chose_right"]].dropna()
    if sub.empty:
        return pd.DataFrame()
    sub = sub.assign(bin=pd.cut(sub[col], EVID_EDGES, labels=False))
    per = (sub.groupby(["group", "subject", "bin"])
              .agg(p=("chose_right", "mean"), n=("chose_right", "size"),
                   x=(col, "mean")).reset_index())
    per = per[per.n >= MIN_TRIALS_PER_EVID_BIN]
    rows = []
    n_in_group = d.groupby("group").subject.nunique()
    for gname in groups:
        need = max(MIN_SUBJECTS_PER_EVID_BIN,
                   int(np.ceil(MIN_GROUP_FRACTION_PER_EVID_BIN
                               * n_in_group.get(gname, 0))))
        for b in sorted(per.bin.unique()):
            s = per[(per.group == gname) & (per.bin == b)]
            if len(s) < need:
                continue
            rows.append(dict(group=gname, bin=int(b), x=float(s.x.mean()),
                             mean=float(s.p.mean()),
                             sem=float(s.p.std(ddof=1) / np.sqrt(len(s))),
                             n_subjects=int(len(s)), n_trials=int(s.n.sum()),
                             n_subjects_in_group=int(n_in_group.get(gname, 0))))
    return pd.DataFrame(rows)


def chronometric_curve(d: pd.DataFrame, col: str, groups: list[str]) -> pd.DataFrame:
    """Per-subject median RT vs |evidence - 0.5| -> group mean +/- SEM."""
    sub = d[["subject", "group", col, "rt"]].dropna()
    if sub.empty:
        return pd.DataFrame()
    sub = sub.assign(diff=(sub[col] - 0.5).abs())
    edges = np.array([-1e-9, 0.08, 0.15, 0.22, 0.30, 0.40, 0.5 + 1e-9])
    sub = sub.assign(bin=pd.cut(sub["diff"], edges, labels=False))
    per = (sub.groupby(["group", "subject", "bin"])
              .agg(rt=("rt", "median"), n=("rt", "size"), x=("diff", "mean"))
              .reset_index())
    per = per[per.n >= MIN_TRIALS_PER_EVID_BIN]
    rows = []
    for gname in groups:
        for b in sorted(per.bin.unique()):
            s = per[(per.group == gname) & (per.bin == b)]
            if len(s) < MIN_SUBJECTS_PER_EVID_BIN:
                continue
            rows.append(dict(group=gname, bin=int(b), x=float(s.x.mean()),
                             mean=float(s.rt.mean()),
                             sem=float(s.rt.std(ddof=1) / np.sqrt(len(s))),
                             n_subjects=int(len(s)), n_trials=int(s.n.sum())))
    return pd.DataFrame(rows)


def rt_density_curve(d: pd.DataFrame, groups: list[str], species: str):
    """Per-subject RT histogram density on a common grid -> group mean +/- SEM."""
    # bin width = pulse interval, edges anchored at 0
    w = PULSE_INTERVAL[species]
    xmax = float(np.nanpercentile(d.rt, 97.5))
    nbin = max(int(np.ceil(xmax / w)), 8)
    edges = np.arange(nbin + 1) * w
    xmax = float(edges[-1])
    centres = 0.5 * (edges[:-1] + edges[1:])
    rows = []
    for gname in groups:
        dens = []
        for _, g in d[d.group == gname].groupby("subject"):
            h, _ = np.histogram(g.rt.to_numpy(), bins=edges, density=True)
            dens.append(h)
        if not dens:
            continue
        D = np.vstack(dens)
        rows.append(dict(group=gname, x=centres, mean=D.mean(0),
                         sem=D.std(0, ddof=1) / np.sqrt(len(D)), n_subjects=len(D)))
    return rows, xmax


# ---- effect sizes / statistics ----
def cliffs_delta(a, b) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sign(a[:, None] - b[None, :]).mean())


def hedges_g(a, b) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if sp == 0:
        return np.nan
    d = (a.mean() - b.mean()) / sp
    return float(d * (1 - 3 / (4 * (n1 + n2) - 9)))


def rank_biserial(u: float, n1: int, n2: int) -> float:
    return float(2.0 * u / (n1 * n2) - 1.0)


def stars(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def _omnibus(samples, groups, family):
    if len(groups) == 2:
        a, b = samples
        if family == "parametric":
            t, p = stats.ttest_ind(a, b, equal_var=False)
            return "Welch t", float(t), float(p), "Hedges' g", hedges_g(a, b)
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        return ("Mann-Whitney U", float(u), float(p), "rank-biserial",
                rank_biserial(u, len(a), len(b)))
    if family == "parametric":
        res = stats.alexandergovern(*samples)
        allx = np.concatenate(samples)
        grand = allx.mean()
        ss_b = sum(len(x) * (x.mean() - grand) ** 2 for x in samples)
        ss_t = ((allx - grand) ** 2).sum()
        eta2 = float(ss_b / ss_t) if ss_t > 0 else np.nan
        return ("Alexander-Govern A", float(res.statistic), float(res.pvalue),
                "eta2", eta2)
    h, p = stats.kruskal(*samples)
    n = sum(len(x) for x in samples)
    return ("Kruskal-Wallis H", float(h), float(p), "eta2_H",
            float((h - len(groups) + 1) / (n - len(groups))))


def _posthoc(df, m, groups, family):
    import scikit_posthocs as sp
    sub = df[["group", m]].dropna()
    if family == "parametric":
        tbl = sp.posthoc_games_howell(sub, val_col=m, group_col="group")
        name, eff_name, eff = "Games-Howell", "Hedges' g", hedges_g
    else:
        tbl = sp.posthoc_dunn(sub, val_col=m, group_col="group", p_adjust="holm")
        name, eff_name, eff = "Dunn (Holm within measure)", "Cliff's delta", cliffs_delta
    rows = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            gi, gj = groups[i], groups[j]
            a = df.loc[df.group == gi, m].dropna().to_numpy()
            b = df.loc[df.group == gj, m].dropna().to_numpy()
            rows.append(dict(measure=m, test=name, comparison=f"{gi} vs {gj}",
                             statistic=np.nan, p_raw=float(tbl.loc[gi, gj]),
                             effect=eff_name, effect_size=eff(a, b),
                             n1=len(a), n2=len(b), role="posthoc"))
    return rows


def run_tests(df, groups, family="parametric") -> pd.DataFrame:
    other = "nonparametric" if family == "parametric" else "parametric"
    rows = []
    for m in MEASURES:
        samples = [df.loc[df.group == g, m].dropna().to_numpy() for g in groups]
        name, statv, p, eff_name, eff_val = _omnibus(samples, groups, family)
        _, _, p_other, _, _ = _omnibus(samples, groups, other)
        rows.append(dict(measure=m, test=name,
                         comparison=("omnibus" if len(groups) > 2
                                     else f"{groups[0]} vs {groups[1]}"),
                         statistic=statv, p_raw=float(p), effect=eff_name,
                         effect_size=eff_val,
                         n1=int(sum(len(s) for s in samples)), n2=np.nan,
                         role="omnibus", p_raw_other=float(p_other)))
        if len(groups) > 2:
            rows.extend(_posthoc(df, m, groups, family))
    out = pd.DataFrame(rows)
    out["p_reported"] = out.p_raw
    out["signif"] = out.p_reported.map(stars)
    out["test_family"] = family
    out["mc_correction"] = "none across measures"
    return out


def descriptives(df, groups) -> pd.DataFrame:
    cols = MEASURES + ["mean_rt", "rt_iqr", "rt_sd", "p_right", "omission_rate",
                       "mean_abs_evidence", "n_trials", "n_sessions",
                       "n_pairs_correct", "n_pairs_error"]
    rows = []
    for m in cols:
        for g in groups:
            x = df.loc[df.group == g, m].dropna()
            rows.append(dict(measure=m, group=g, n=len(x), mean=x.mean(),
                             sd=x.std(ddof=1), median=x.median(),
                             q25=x.quantile(.25), q75=x.quantile(.75)))
    return pd.DataFrame(rows)


# ---- figure ----
def _style_axes(ax, fs):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6 * fs)
    ax.grid(False)
    ax.set_facecolor(SURFACE)


def _panel_letter(ax, k, fs, dx=-0.30):
    ax.text(dx, 1.12, PANEL_LETTERS[k], transform=ax.transAxes,
            fontsize=10 * fs, fontweight="bold", color=INK, va="top", ha="left")


# probability measures: no y ticks above 1.0
_PROB_MEASURES = {"accuracy", "p_rep_correct", "p_rep_error"}


def _brackets(ax, tests, measure, groups, fs):
    """Significance brackets, only on pairs that are actually significant."""
    if len(groups) == 2:
        om = tests[(tests.measure == measure) & (tests.role == "omnibus")].iloc[0]
        sig = [(0, 1, om.p_reported)] if om.p_reported < 0.05 else []
    else:
        ph = tests[(tests.measure == measure) & (tests.role == "posthoc")
                   & (tests.p_reported < 0.05)]
        sig = []
        for _, r in ph.iterrows():
            gi, gj = r.comparison.split(" vs ")
            sig.append((groups.index(gi), groups.index(gj), r.p_reported))
    if not sig:
        return
    sig.sort(key=lambda t: abs(t[1] - t[0]))
    lo, hi = ax.get_ylim()
    step = (hi - lo) * 0.13
    for n, (i, j, pv) in enumerate(sig):
        y = hi + step * n + step * 0.25
        ax.plot([i, i, j, j], [y, y + step * .16, y + step * .16, y],
                lw=0.7 * fs, color=INK, clip_on=False)
        ax.text((i + j) / 2, y + step * .20, stars(pv), ha="center", va="bottom",
                fontsize=8 * fs, color=INK)
    ax.set_ylim(lo, hi + step * (len(sig) + 0.45))
    if measure in _PROB_MEASURES:
        # keep the bracket headroom, drop ticks above 1.0
        import matplotlib.ticker as mticker
        ticks = [t for t in ax.get_yticks() if t <= 1.0 + 1e-9]
        if ticks:
            ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))


def make_figure(tab, groups, display, tests, counts, curves, out_base,
                species, fs=1.0):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    missing = [g for g in groups if g not in GROUP_COLOR]
    if missing:
        raise SystemExit(f"no colour assigned for group(s) {missing}; add them to "
                         "GROUP_COLOR rather than falling back to panel order")
    colors = {g: GROUP_COLOR[g] for g in groups}
    labels = [f"{display[g]}\n(n={counts[g]})" for g in groups]

    # canvas scales as fs**0.55, so text grows relative to the figure
    fig, axes = plt.subplots(2, 4, figsize=(9.8 * fs ** 0.55, 4.9 * fs ** 0.55))
    fig.patch.set_facecolor(SURFACE)
    ax = axes.ravel()

    # --- swarm panels ---
    for m in MEASURES:
        k = MEASURE_SLOT[m]
        a = ax[k]
        sub = tab[["group", m]].dropna()
        sns.swarmplot(data=sub, x="group", y=m, order=groups, hue="group",
                      hue_order=groups, palette=colors, ax=a,
                      size=2.8 * fs ** 0.7, alpha=0.9, linewidth=0, legend=False)
        for i, g in enumerate(groups):
            a.hlines(sub.loc[sub.group == g, m].mean(), i - 0.30, i + 0.30,
                     color=INK, lw=1.4 * fs, zorder=10)
        if m in ("accuracy", "p_rep_correct", "p_rep_error"):
            a.axhline(0.5, color=INK, lw=0.5 * fs, ls=(0, (3, 3)), zorder=0)
        if m == "reset":
            a.axhline(0.0, color=INK, lw=0.5 * fs, ls=(0, (3, 3)), zorder=0)
        a.set_xlabel("")
        a.set_ylabel(MEASURE_LABEL[m], fontsize=7.5 * fs, color=INK)
        a.set_title(MEASURE_TITLE[m], fontsize=7.5 * fs, color=INK, pad=3 * fs)
        a.set_xticks(range(len(groups)))
        a.set_xticklabels(labels, fontsize=6.8 * fs, color=INK)
        a.tick_params(axis="y", labelsize=6.5 * fs, colors=INK,
                      length=2.5 * fs, width=0.6 * fs)
        a.tick_params(axis="x", length=0)
        _style_axes(a, fs)
        _panel_letter(a, k, fs)
        _brackets(a, tests, m, groups, fs)

    # --- paired post-error trajectory ---
    # one line per subject, after-correct -> after-error
    a = ax[TRAJ_SLOT]
    a.axhline(0.5, color=INK, lw=0.5 * fs, ls=(0, (3, 3)), zorder=0)
    for g in groups:
        sub = tab[tab.group == g][["p_rep_correct", "p_rep_error"]].dropna()
        for _, row in sub.iterrows():
            a.plot([0, 1], [row.p_rep_correct, row.p_rep_error],
                   color=colors[g], lw=0.5 * fs, alpha=0.35,
                   solid_capstyle="round", zorder=2)
        a.plot([0, 1], [sub.p_rep_correct.mean(), sub.p_rep_error.mean()],
               color=colors[g], lw=2.2 * fs, marker="o",
               markersize=3.4 * fs ** 0.7, zorder=5,
               label=f"{display[g]}")
    a.set_xlim(-0.28, 1.28)
    a.set_xticks([0, 1])
    a.set_xticklabels(["after\ncorrect", "after\nerror"],
                      fontsize=6.8 * fs, color=INK)
    a.set_ylabel("P(repeat)", fontsize=7.5 * fs, color=INK)
    a.set_title("Post-error level", fontsize=7.5 * fs, color=INK, pad=3 * fs)
    a.tick_params(axis="y", labelsize=6.5 * fs, colors=INK,
                  length=2.5 * fs, width=0.6 * fs)
    a.tick_params(axis="x", length=0)
    _style_axes(a, fs)
    _panel_letter(a, TRAJ_SLOT, fs)

    # per-group test of the post-error level against chance
    marks = []
    for g in groups:
        x = tab.loc[tab.group == g, "p_rep_error"].dropna()
        pv = stats.ttest_1samp(x, 0.5)[1] if len(x) > 1 else np.nan
        marks.append(f"{display[g]} {stars(pv)}")
    a.text(0.5, -0.30, "vs chance:  " + "   ".join(marks),
           transform=a.transAxes, ha="center", va="top",
           fontsize=6.0 * fs, color=INK)

    # --- psychometric ---
    a = ax[PSYCHO_SLOT]
    psy, psy_kind = curves["psychometric"], curves["psychometric_kind"]
    for g in groups:
        s = psy[psy.group == g].sort_values("x")
        if s.empty:
            continue
        a.plot(s.x, s["mean"], "-o", color=colors[g], lw=1.1 * fs,
               ms=2.6 * fs ** 0.7, mew=0, zorder=5)
        a.fill_between(s.x, s["mean"] - s["sem"], s["mean"] + s["sem"],
                       color=colors[g], alpha=0.22, lw=0)
    a.axhline(0.5, color=INK, lw=0.5 * fs, ls=(0, (3, 3)), zorder=0)
    a.axvline(0.5, color=INK, lw=0.5 * fs, ls=(0, (3, 3)), zorder=0)
    a.set_ylim(0, 1)
    a.set_xlim(0, 1)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    a.set_xticklabels(["0", ".25", ".5", ".75", "1"], rotation=0)
    a.set_xlabel(("rightward evidence"
                  + ("\n(realised)" if psy_kind == "realised" else "")),
                 fontsize=7.5 * fs, color=INK)
    a.set_ylabel("P(choose right)", fontsize=7.5 * fs, color=INK)
    a.set_title("Psychometric", fontsize=7.5 * fs, color=INK, pad=3 * fs)
    a.tick_params(labelsize=6.5 * fs, colors=INK, length=2.5 * fs, width=0.6 * fs)
    _style_axes(a, fs)
    _panel_letter(a, PSYCHO_SLOT, fs)

    # --- RT distribution ---
    a = ax[RTDIST_SLOT]
    dens, xmax = curves["rt_density"], curves["rt_xmax"]
    for r in dens:
        a.plot(r["x"], r["mean"], "-", color=colors[r["group"]], lw=1.2 * fs)
        a.fill_between(r["x"], r["mean"] - r["sem"], r["mean"] + r["sem"],
                       color=colors[r["group"]], alpha=0.22, lw=0)
    a.set_xlim(0, xmax)
    a.set_ylim(bottom=0)
    a.set_xlabel("RT (s)", fontsize=7.5 * fs, color=INK)
    a.set_ylabel("density", fontsize=7.5 * fs, color=INK)
    a.set_title("RT distribution", fontsize=7.5 * fs, color=INK, pad=3 * fs)
    a.tick_params(labelsize=6.5 * fs, colors=INK, length=2.5 * fs, width=0.6 * fs)
    _style_axes(a, fs)
    _panel_letter(a, RTDIST_SLOT, fs)

    # single legend in the RT-distribution panel
    handles = [plt.Line2D([], [], color=colors[g], lw=1.6 * fs, label=display[g])
               for g in groups]
    a.legend(handles=handles, fontsize=6.3 * fs, frameon=False,
             loc="upper right", handlelength=1.2, borderaxespad=0.2,
             labelspacing=0.28, handletextpad=0.5)

    fig.tight_layout(h_pad=2.4 * fs, w_pad=1.9 * fs)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=600, facecolor=SURFACE,
                    bbox_inches="tight")
    plt.close(fig)


# ---- caption ----
PSYCHO_TEXT = {
    "marmoset": ("the NOMINAL fraction of the designed 40-bin stimulus that "
                 "pointed right (numflashright/40). randomProb randomises this "
                 "per trial, so it is exogenous: it does not depend on when the "
                 "animal responded."),
    "human": ("the per-trial p_R that the task's coin-flip cascade drew "
              "(`probflashright`), binned. It is exogenous."),
    "mouse": ("the REALISED fraction of the flashes actually seen before the "
              "response that pointed right. The 80-20 condition holds nominal "
              "difficulty fixed, so mice have no exogenous per-trial difficulty "
              "to plot against and this is the only psychometric available. It "
              "is endogenous -- a trial can end early partly BECAUSE the "
              "evidence was one-sided -- which steepens the curve, so its slope "
              "must not be compared quantitatively with the marmoset or human "
              "curve."),
}
SPECIES_NOTE = {
    "human": ("Cohort note. The three human groups did NOT receive the same mix "
              "of trial difficulties. TD and ASD subjects took ~36% of their "
              "test trials off the coin-flip cascade's Uniform(0,1) branch "
              "(~15% at |p_R - 0.5| >= 0.3), whereas the PMS block took only "
              "~6% (~2.5% extreme). That is why the PMS psychometric in D is "
              "shorter: PMS subjects have too few trials in the extreme and the "
              "near-chance bins to clear the coverage rule. It does NOT explain "
              "the accuracy result: mean |p_R - 0.5| is nearly identical across "
              "groups (the uniform branch adds near-chance trials as well as "
              "easy ones), and restricting accuracy to the four difficulty "
              "levels all three groups share (70/30 and 60/40) leaves the TD-PMS "
              "gap essentially intact (Hedges' g 1.76 -> 1.60, Welch "
              "p = 2.7e-9)."),
    "marmoset": ("Cohort note. n = 46, not the 49 marmosets in the full data "
                 "set: Mara and River never ran the randomProb condition, and "
                 "Nathanial fails `passes_our_acc_trial_QC`."),
    "mouse": ("Cohort note. The 62 mice are the QC-filtered cohort "
              "(`passes_our_acc_trial_QC`, which is all-or-nothing per mouse "
              "and excludes 8 animals). 80-20 is a single fixed difficulty, so "
              "there is no exogenous per-trial difficulty for mice; see the "
              "note on panel D."),
}
TIMESCALE_TEXT = {
    "marmoset": "4 Hz pulses (0.25 s bins), 10 s response window",
    "human": "4 Hz pulses (0.25 s bins), 10 s response window",
    "mouse": "10 Hz pulses (0.10 s bins), 5 s response window",
}


def write_caption(species, groups, display, counts, tests, tab, notes,
                  curves, family, path):
    n_groups = len(groups)
    if family == "parametric":
        omni = "Welch's t-test" if n_groups == 2 else "Alexander-Govern Welch-type ANOVA"
        post = "Games-Howell post-hoc" if n_groups > 2 else None
        eff = "Hedges' g" + ("" if n_groups == 2 else " (eta^2 for the omnibus)")
        other = "Mann-Whitney U" if n_groups == 2 else "Kruskal-Wallis H"
    else:
        omni = "Mann-Whitney U" if n_groups == 2 else "Kruskal-Wallis H"
        post = "Dunn post-hoc (Holm-adjusted within measure)" if n_groups > 2 else None
        eff = "rank-biserial correlation" if n_groups == 2 else "Cliff's delta"
        other = "Welch's t-test" if n_groups == 2 else "Alexander-Govern"

    gloss = {"HET": "Shank3 heterozygote", "HOM": "Shank3 homozygote",
             "TD": "typically developing", "PMS": "Phelan-McDermid syndrome",
             "ASD": "idiopathic autism spectrum disorder"}
    L = []
    L.append(f"Figure. Task behaviour by group, {species} "
             f"({CONDITION_LABEL[species]}).")
    L.append("")
    L.append("Each point is one subject. The horizontal bar is the group mean. "
             "Groups: " + ", ".join(
                 f"{display[g]}"
                 + (f" ({gloss[display[g]]})" if display[g] in gloss else "")
                 + f" n={counts[g]}" for g in groups) + ". "
             f"Task timescale: {TIMESCALE_TEXT[species]}; RTs are NOT on a scale "
             "shared with the other species.")
    L.append("")
    L.append("Panels. (A) accuracy, the fraction of non-omission trials answered "
             "correctly. (B) median reaction time; RT is strongly right-skewed "
             "in all three species, so the median rather than the mean is "
             "plotted (the mean is in the descriptives file). (C) RT "
             "coefficient of variation (SD/mean), a dimensionless spread "
             "measure; the IQR in seconds is in the descriptives file. "
             "(D) psychometric function: P(choose right) against "
             + PSYCHO_TEXT[species] +
             " Points are the mean across subjects of each subject's own "
             "within-bin proportion; the band is +/- 1 SEM across subjects. A "
             "bin is drawn only where at least half the group (and at least 3 "
             "subjects) contributed 5 or more trials to it, so a bin reached by "
             "only a minority of the group is omitted rather than plotted as if "
             "it described the group; this is why curves can differ in length "
             "between groups. Per-bin subject and trial counts are in the "
             "descriptives file. "
             "(E) reaction-time distribution: each subject's RT density on a "
             "common grid, averaged within group, band +/- 1 SEM across "
             "subjects; the x-axis is truncated at the 97.5th percentile of "
             "pooled RT. (F, G) P(the subject repeats the previous trial's "
             "choice), after a correct trial and after an error respectively. "
             "(H) the within-subject difference F - G, i.e. how much the "
             "subject reset its side preference after a mistake.")
    L.append("")
    L.append("Choice history (F, G, H) uses only CONSECUTIVE trials within a "
             "session: the two trials' `trial` indices must differ by exactly 1, "
             "so an omission or a gap in the record breaks the chain rather than "
             "pairing trials that were far apart in time. Pair counts were "
             "accumulated per session and pooled per subject weighted by the "
             "number of pairs. A dashed line marks chance (0.5) in A, F and G, "
             "and zero in H.")
    L.append("")
    L.append("Omissions were excluded from every panel and counted separately: "
             + ", ".join(f"{display[g]} "
                         f"{100 * tab.loc[tab.group == g, 'omission_rate'].mean():.2f}%"
                         for g in groups)
             + " of trials (subject-mean). They are not given a panel because "
               "the rate is zero or near-zero in all three species; the "
               "per-subject rates are in the descriptives file.")
    L.append("")
    if species in SPECIES_NOTE:
        L.append(SPECIES_NOTE[species])
        L.append("")
    mae = {g: tab.loc[tab.group == g, "mean_abs_evidence"].mean() for g in groups}
    if np.isfinite(list(mae.values())).any():
        L.append("Stimulus composition check. Mean |evidence - 0.5| per subject, "
                 "by group: "
                 + ", ".join(f"{display[g]} {mae[g]:.3f}" for g in groups)
                 + ". If two groups were not run on the same mix of difficulties, "
                   "an accuracy difference between them is partly a difference in "
                   "the task rather than in the subject, so this is reported "
                   "rather than assumed away.")
        L.append("")
    L.append(f"Statistics. Group differences in the six scalar measures (A, B, "
             f"C, F, G, H) were assessed with {omni}"
             + (f", followed by {post}" if post else "")
             + f"; effect sizes are {eff}. The test family is Welch-type "
               "throughout and was chosen a priori, not by screening the data "
               "for normality. p-values are NOT corrected across the six "
               "measures"
             + (f"; {post.split(' post-hoc')[0]} controls the family-wise error "
                "rate within each measure's own set of pairwise comparisons."
                if post else ".")
             + f" The {other} equivalent was computed for every comparison and "
               "is in the tests file as `p_raw_other`, as a sensitivity check. "
               "The two curve panels (D, E) are descriptive and carry no test. "
               "* p < 0.05, ** p < 0.01, *** p < 0.001; brackets are drawn only "
               "on significant pairs.")
    L.append("")
    L.append("Statistics")
    L.append("-" * 78)
    om = tests[tests.role == "omnibus"]
    for _, r in om.iterrows():
        eff_txt = (f", {r.effect}={r.effect_size:.3f}"
                   if r.effect and np.isfinite(r.effect_size) else "")
        L.append(f"  {MEASURE_TITLE[r.measure]:<24s} {r.test}: "
                 f"stat={r.statistic:.3f}, p={r.p_reported:.4g} ({r.signif})"
                 + eff_txt + f"   [other family p={r.p_raw_other:.4g}]")
    ph = tests[tests.role == "posthoc"]
    if len(ph):
        L.append("")
        L.append("  Post-hoc:")
        for _, r in ph.iterrows():
            L.append(f"    {MEASURE_TITLE[r.measure]:<22s} {r.comparison:<26s} "
                     f"p={r.p_reported:.4g} ({r.signif}), "
                     f"{r.effect}={r.effect_size:.3f}")
    L.append("")
    L.append("Group means")
    L.append("-" * 78)
    L.append(f"  {'measure':<24s}" + "".join(f"{display[g]:>14s}" for g in groups))
    for m in MEASURES:
        L.append(f"  {MEASURE_TITLE[m]:<24s}"
                 + "".join(f"{tab.loc[tab.group == g, m].mean():14.4f}"
                           for g in groups))
    L.append("")
    L.append("Data")
    L.append("-" * 78)
    for k, v in notes.items():
        L.append(f"  {k}: {v}")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", required=True, choices=sorted(SPECIES_GROUPS))
    ap.add_argument("--csv", default=None,
                    help="trials file; defaults to the species' canonical cohort file")
    ap.add_argument("--out", default="figures_behaviour")
    ap.add_argument("--test", default="parametric",
                    choices=["parametric", "nonparametric"],
                    help="primary test family; the other is still computed and "
                         "written to the tests CSV as a sensitivity check")
    ap.add_argument("--font-scale", type=float, default=1.6,
                    help="multiplier on every text and line size. Default 1.6 is "
                         "sized for a talk; pass 1.0 for the compact "
                         "journal-column version.")
    ap.add_argument("--allow-cohort-mismatch", action="store_true",
                    help="downgrade the per-group n assertion to a warning. Do "
                         "not use for anything that will be shown.")
    args = ap.parse_args()

    species = args.species
    groups, display = SPECIES_GROUPS[species]
    csv = args.csv or DEFAULT_CSV[species]
    os.makedirs(args.out, exist_ok=True)

    notes: dict = {}
    print(f"Reading {csv} ...")
    d, omis = LOADERS[species](csv, notes)

    bad = sorted(set(d.group.unique()) - set(groups))
    if bad:
        print(f"  dropping rows from unexpected group(s): {bad}")
        d = d[d.group.isin(groups)].copy()
        omis = omis[omis.group.isin(groups)].copy()

    tab = per_subject_table(d, omis, notes)
    counts = tab.group.value_counts().reindex(groups).fillna(0).astype(int).to_dict()
    print(f"{species}: {len(tab)} subjects, {len(d)} analysed trials; "
          f"per group {counts}")

    exp = EXPECT_N[species]
    if counts != exp:
        msg = (f"COHORT MISMATCH for {species}: expected {exp}, got {counts}. "
               f"Source file: {os.path.abspath(csv)}")
        if not args.allow_cohort_mismatch:
            raise SystemExit("FATAL: " + msg)
        print("WARNING: " + msg)

    # ---- curves ----
    has_nominal = bool(np.isfinite(d.evid_nominal).any())
    psy_col = "evid_nominal" if has_nominal else "evid_seen"
    psy_kind = "nominal" if has_nominal else "realised"
    curves = {
        "psychometric": psychometric_curve(d, psy_col, groups),
        "psychometric_kind": psy_kind,
    }
    dens, xmax = rt_density_curve(d, groups, species)
    curves["rt_density"] = dens
    curves["rt_xmax"] = xmax

    # extra curves, CSV only
    extra = []
    for name, cur in [
        (f"psychometric_{psy_kind}", curves["psychometric"]),
        ("psychometric_realised", psychometric_curve(d, "evid_seen", groups)),
        ("chronometric_nominal",
         chronometric_curve(d, "evid_nominal", groups) if has_nominal
         else pd.DataFrame()),
    ]:
        if len(cur):
            extra.append(cur.assign(measure=name))

    # ---- tests ----
    tests = run_tests(tab, groups, family=args.test)
    desc = descriptives(tab, groups)
    if extra:
        curve_df = pd.concat(extra, ignore_index=True)
        curve_df = curve_df.rename(columns={"mean": "value"})
        desc = pd.concat(
            [desc, curve_df[["measure", "group", "bin", "x", "value", "sem",
                             "n_subjects", "n_trials"]]],
            ignore_index=True)

    notes["psychometric_x"] = psy_kind
    notes["n_subjects"] = int(len(tab))
    notes["n_analysed_trials"] = int(len(d))
    notes["n_sessions"] = int(d.session.nunique())

    base = os.path.join(args.out, f"{species}_behaviour")
    stem = os.path.join(args.out, species)
    make_figure(tab, groups, display, tests, counts, curves, base, species,
                fs=args.font_scale)
    write_caption(species, groups, display, counts, tests, tab, notes, curves,
                  args.test, f"{stem}_caption.txt")

    tests.to_csv(f"{stem}_tests.csv", index=False)
    desc.to_csv(f"{stem}_descriptives.csv", index=False)
    tab.to_csv(f"{stem}_per_subject.csv", index=False)
    with open(f"{stem}_manifest.json", "w") as f:
        json.dump(dict(species=species, source_csv=os.path.abspath(csv),
                       source_sha256=sha256(csv),
                       condition=CONDITION_LABEL[species],
                       measures=MEASURES, groups=groups, per_group_n=counts,
                       expected_per_group_n=exp,
                       cohort_assert_passed=(counts == exp),
                       test_family=args.test,
                       mc_correction="none across measures",
                       psychometric_x=psy_kind,
                       pulse_interval_s=PULSE_INTERVAL[species],
                       font_scale=args.font_scale,
                       data_notes=notes), f, indent=2)

    om = tests[tests.role == "omnibus"]
    print(f"\nOmnibus ({args.test}, UNCORRECTED across measures):")
    print(om[["measure", "test", "statistic", "p_reported", "signif",
              "effect", "effect_size", "p_raw_other"]]
          .to_string(index=False, float_format=lambda v: f"{v:9.4f}"))
    ph = tests[tests.role == "posthoc"]
    if len(ph):
        print("\nPost-hoc:")
        print(ph[["measure", "comparison", "p_reported", "signif", "effect_size"]]
              .to_string(index=False, float_format=lambda v: f"{v:9.4f}"))
    print("\nGroup means:")
    print(tab.groupby("group")[MEASURES].mean().reindex(groups)
          .to_string(float_format=lambda v: f"{v:9.4f}"))
    print(f"\nWrote {base}.png/.svg/.pdf and the caption/tests/descriptives/"
          "per_subject/manifest files")


if __name__ == "__main__":
    main()
