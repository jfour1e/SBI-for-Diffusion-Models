#!/usr/bin/env python
"""Summarise a posterior-predictive run (cohort_ppc_simulate.py output) against the observed data.

Writes into each PPC_DIR:
  ppc_group.csv       per group (humans also per file subgroup, e.g. ASD vs ASD profound): observed value,
                      predictive median and 95% interval, two-sided posterior-predictive p, for accuracy,
                      mean / median RT, P(repeat) after a correct / an error trial, pooled RT quantiles of
                      correct and error trials, and accuracy by stimulus condition
  ppc_units.csv       per unit: observed vs predictive mean / 95% interval / p for the per-unit statistics
  ppc_coverage.csv    per group: fraction of units whose observed statistic lies in its 95% interval
  ppc_rt_density.csv  log-RT histogram per group, observed and predictive band
  ppc.{png,svg,pdf}, ppc_caption.txt, ppc_manifest.json

Group values weight every subject / animal equally (an animal's sessions are averaged first); RT
quantiles and condition accuracies pool trials.

Usage:
  .venv/bin/python scripts/cohort_ppc_summary.py cohort_npe_runs/ens_marm3_all49/real_70-30/ppc_unit [...]
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from model_param_figures import AXIS, GROUP_COLOR, INK, PANEL_LETTERS, SPECIES_GROUPS, SURFACE  # noqa: E402

UNIT_STATS = ["accuracy", "mean_rt", "median_rt", "stay_after_correct", "stay_after_error"]
QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)
MARMOSET_STRENGTH = ([0.0, 0.55, 0.65, 0.75, 1.01], ["<0.55", "0.55-0.65", "0.65-0.75", ">=0.75"])
N_RT_BINS = 40


def load(ppc_dir: str):
    obs = dict(np.load(os.path.join(ppc_dir, "observed.npz")))
    files = sorted(glob.glob(os.path.join(ppc_dir, "sim_*.npz")))
    if not files:
        raise SystemExit(f"no sim_*.npz in {ppc_dir}")
    metas = []
    for f in files:
        with open(f[:-4] + ".json") as fh:
            metas.append(json.load(fh))
    for key in ("fit_dir", "mode", "species", "stage", "seed", "n_trials"):
        if len({str(m[key]) for m in metas}) != 1:
            raise SystemExit(f"{ppc_dir}: sim files disagree on {key}")
    if len({m["task"] for m in metas}) != len(metas):
        raise SystemExit(f"{ppc_dir}: duplicate tasks")
    sims = [np.load(f) for f in files]
    rt = np.concatenate([s["rt"] for s in sims])
    ch = np.concatenate([s["choice_right"] for s in sims])
    to = np.concatenate([s["timeout"] for s in sims])
    return obs, rt, ch, to, metas, files


# ---- statistics ----

def unit_stats(rt: np.ndarray, ch: np.ndarray, obs: dict) -> dict[str, np.ndarray]:
    """rt, ch (K, N) -> {stat: (K, U)}."""
    off, n = obs["offset"], obs["n"]
    correct = ch == obs["correct_right"][None]
    usum = lambda a: np.add.reduceat(a.astype(np.float64), off, axis=1)  # noqa: E731
    valid = np.r_[False, ~obs["session_start"][1:]][None]
    rep = np.zeros_like(ch)
    rep[:, 1:] = ch[:, 1:] == ch[:, :-1]
    prev_ok = np.zeros_like(ch)
    prev_ok[:, 1:] = correct[:, :-1]
    after_c, after_e = valid & prev_ok, valid & ~prev_ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "accuracy": usum(correct) / n,
            "mean_rt": usum(rt) / n,
            "median_rt": np.stack([np.median(rt[:, o:o + k], axis=1) for o, k in zip(off, n)], 1),
            "stay_after_correct": usum(rep & after_c) / usum(after_c),
            "stay_after_error": usum(rep & after_e) / usum(after_e),
        }


def owner_weights(owners: np.ndarray, members: np.ndarray) -> np.ndarray:
    """(U,) weights over `members` giving every owner (subject / animal) equal weight."""
    w = np.zeros(len(owners))
    own = owners[members]
    _, inv, cnt = np.unique(own, return_inverse=True, return_counts=True)
    w[members] = 1.0 / cnt[inv]
    return w


def weighted_mean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """x (K, U) -> (K,) mean with weights w (U,), ignoring non-finite entries."""
    ok = np.isfinite(x) & (w[None] > 0)
    return np.where(ok, x, 0.0) @ w / np.maximum(ok @ w, 1e-300)


def condition_labels(obs: dict, species: str) -> tuple[np.ndarray, list[str]] | None:
    if species == "human":
        d = np.round(np.abs(obs["cond"] - 0.5), 2)
        lab = np.where(d == 0.2, "70:30", np.where(d == 0.1, "60:40", "other"))
        return lab, ["70:30", "60:40", "other"]
    if species == "marmoset":
        edges, names = MARMOSET_STRENGTH
        return np.array(names)[np.digitize(obs["cond"], edges[1:-1])], names
    return None


def ppp(sim: np.ndarray, o: float) -> float:
    sim = sim[np.isfinite(sim)]
    if not np.isfinite(o) or sim.size == 0:
        return np.nan
    return float(min(1.0, 2 * min((sim >= o).mean(), (sim <= o).mean())))


def row(o: float, sim: np.ndarray, **key) -> dict:
    lo, med, hi = np.nanpercentile(sim, [2.5, 50, 97.5]) if np.isfinite(sim).any() else (np.nan,) * 3
    return {**key, "observed": o, "pred_median": med, "pred_lo95": lo, "pred_hi95": hi,
            "inside95": bool(lo <= o <= hi) if np.isfinite(o) else np.nan, "ppp": ppp(sim, o)}


def group_table(obs, rt, ch, us_obs, us_sim, species, grouping, labels) -> pd.DataFrame:
    owners = obs["owners"]
    unit_of_trial = np.repeat(np.arange(len(obs["n"])), obs["n"])
    cond = condition_labels(obs, species)
    ok_obs = obs["choice_right"] == obs["correct_right"]
    ok_sim = ch == obs["correct_right"][None]
    rows = []
    for g in pd.unique(labels):
        members = labels == g
        w = owner_weights(owners, members)
        key = dict(grouping=grouping, group=g, n_units=int(members.sum()), n_owners=len(np.unique(owners[members])))
        for s in UNIT_STATS:
            rows.append(row(float(weighted_mean(us_obs[s], w)[0]), weighted_mean(us_sim[s], w), stat=s, **key))
        tmask = members[unit_of_trial]
        for outcome, o_mask, s_mask in (("correct", ok_obs, ok_sim), ("error", ~ok_obs, ~ok_sim)):
            o_q = np.quantile(obs["rt"][tmask & o_mask], QUANTILES) if (tmask & o_mask).any() else [np.nan] * 5
            s_q = np.array([np.quantile(rt[k, tmask & s_mask[k]], QUANTILES) if (tmask & s_mask[k]).any()
                            else [np.nan] * 5 for k in range(len(rt))])
            for j, q in enumerate(QUANTILES):
                rows.append(row(float(o_q[j]), s_q[:, j], stat=f"rt_q{int(q * 100):02d}_{outcome}", **key))
        if cond is not None:
            lab, names = cond
            for c in names:
                m = tmask & (lab == c)
                if m.sum() >= 20:
                    rows.append(row(float(ok_obs[m].mean()), ok_sim[:, m].mean(1), stat=f"accuracy_cond_{c}",
                                    n_trials=int(m.sum()), **key))
    return pd.DataFrame(rows)


def unit_table(obs, us_obs, us_sim) -> pd.DataFrame:
    base = pd.DataFrame({"unit": obs["ids"], "owner": obs["owners"], "group": obs["groups"],
                         "subgroup": obs["subgroups"], "n_trials": obs["n"]})
    cols = {}
    for s in UNIT_STATS:
        o, sim = us_obs[s][0], us_sim[s]
        with np.errstate(invalid="ignore"):
            lo, hi = np.nanpercentile(sim, [2.5, 97.5], axis=0)
        cols[f"{s}_obs"] = o
        cols[f"{s}_pred"] = np.nanmean(sim, 0)
        cols[f"{s}_lo95"] = lo
        cols[f"{s}_hi95"] = hi
        cols[f"{s}_ppp"] = [ppp(sim[:, i], o[i]) for i in range(len(o))]
    return pd.concat([base, pd.DataFrame(cols)], axis=1)


def coverage_table(units: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = ["group"] + (["subgroup"] if (units.group != units.subgroup).any() else [])
    for col in cols:
        for g, d in units.groupby(col, sort=False):
            for s in UNIT_STATS:
                ok = d[f"{s}_obs"].notna() & d[f"{s}_lo95"].notna()
                inside = (d[f"{s}_obs"] >= d[f"{s}_lo95"]) & (d[f"{s}_obs"] <= d[f"{s}_hi95"])
                rows.append({"grouping": col, "group": g, "stat": s, "n_units": int(ok.sum()),
                             "coverage95": float(inside[ok].mean()) if ok.any() else np.nan,
                             "frac_ppp_lt_05": float((d.loc[ok, f"{s}_ppp"] < 0.05).mean()) if ok.any() else np.nan})
    return pd.DataFrame(rows)


def rt_density(obs, rt, labels, t_max: float) -> tuple[pd.DataFrame, np.ndarray]:
    edges = np.linspace(np.log(max(0.05, obs["rt"].min())), np.log(t_max), N_RT_BINS + 1)
    unit_of_trial = np.repeat(np.arange(len(obs["n"])), obs["n"])
    rows = []
    for g in pd.unique(labels):
        m = labels[unit_of_trial] == g
        o = np.histogram(np.log(obs["rt"][m]), edges, density=True)[0]
        s = np.stack([np.histogram(np.log(np.maximum(rt[k, m], 1e-6)), edges, density=True)[0]
                      for k in range(len(rt))])
        lo, med, hi = np.percentile(s, [2.5, 50, 97.5], axis=0)
        for b in range(N_RT_BINS):
            rows.append({"group": g, "log_rt_lo": edges[b], "log_rt_hi": edges[b + 1], "observed": o[b],
                         "pred_lo95": lo[b], "pred_median": med[b], "pred_hi95": hi[b]})
    return pd.DataFrame(rows), edges


# ---- figure ----

def _style(ax, fs):
    ax.set_facecolor(SURFACE)
    ax.tick_params(labelsize=6.5 * fs, colors=INK, length=2.5 * fs, width=0.6 * fs)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6 * fs)


def _interval_panel(ax, gt, groups, stats, xlabels, fs):
    """Observed (black diamond) vs predictive 95% interval (coloured bar) per group x statistic;
    `xlabels` None labels the groups."""
    width = 0.8 / len(groups)
    xs = []
    for i, s in enumerate(stats):
        for j, g in enumerate(groups):
            x = i - 0.4 + width * (j + 0.5)
            xs.append(x)
            r = gt[(gt.group == g) & (gt.stat == s)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.vlines(x, r.pred_lo95, r.pred_hi95, color=GROUP_COLOR[g], lw=3.2 * fs, alpha=0.55)
            ax.hlines(r.pred_median, x - width * 0.3, x + width * 0.3, color=GROUP_COLOR[g], lw=1.0 * fs)
            ax.plot(x, r.observed, marker="D", ms=2.8 * fs, color=INK, zorder=5)
    if xlabels is None:
        ax.set_xticks(xs)
        ax.set_xticklabels(groups, fontsize=6.5 * fs, color=INK)
    else:
        ax.set_xticks(range(len(stats)))
        ax.set_xticklabels(xlabels, fontsize=6.5 * fs, color=INK)
    ax.tick_params(axis="x", length=0)


def make_figure(gt, units, dens, groups, display, counts, out_base, fs=1.4):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    missing = [g for g in groups if g not in GROUP_COLOR]
    if missing:
        raise SystemExit(f"no colour assigned for group(s) {missing}")
    fig, axes = plt.subplots(2, 3, figsize=(7.2 * fs ** 0.55, 4.8 * fs ** 0.55))
    fig.patch.set_facecolor(SURFACE)
    gt = gt[gt.grouping == "group"]

    ax = axes[0, 0]
    for g in groups:
        d = dens[dens.group == g]
        x = np.exp(0.5 * (d.log_rt_lo + d.log_rt_hi))
        ax.fill_between(x, d.pred_lo95, d.pred_hi95, color=GROUP_COLOR[g], alpha=0.3, lw=0)
        ax.plot(x, d.observed, color=GROUP_COLOR[g], lw=1.0 * fs, label=f"{display[g]} (n={counts[g]})")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.set_xlabel("RT (s)", fontsize=7.5 * fs, color=INK)
    ax.set_ylabel("Density (per log s)", fontsize=7.5 * fs, color=INK)
    ax.legend(frameon=False, fontsize=6 * fs, handlelength=1.2)

    _interval_panel(axes[0, 1], gt, groups, ["accuracy"], None, fs)
    axes[0, 1].set_xticklabels([display[g] for g in groups])
    axes[0, 1].set_ylabel("Accuracy", fontsize=7.5 * fs, color=INK)
    _interval_panel(axes[0, 2], gt, groups, ["stay_after_correct", "stay_after_error"],
                    ["after correct", "after error"], fs)
    axes[0, 2].set_ylabel("P(repeat previous choice)", fontsize=7.5 * fs, color=INK)

    for ax, s, lab in ((axes[1, 0], "accuracy", "accuracy"), (axes[1, 1], "median_rt", "median RT (s)")):
        for g in groups:
            d = units[units.group == g]
            ax.errorbar(d[f"{s}_obs"], d[f"{s}_pred"], yerr=[d[f"{s}_pred"] - d[f"{s}_lo95"], d[f"{s}_hi95"] - d[f"{s}_pred"]],
                        fmt="o", ms=1.8 * fs, color=GROUP_COLOR[g], ecolor=GROUP_COLOR[g], elinewidth=0.3 * fs,
                        alpha=0.6, lw=0)
        lim = [np.nanmin(units[[f"{s}_obs", f"{s}_lo95"]].to_numpy()), np.nanmax(units[[f"{s}_obs", f"{s}_hi95"]].to_numpy())]
        ax.plot(lim, lim, color=INK, lw=0.6 * fs, ls="--", zorder=0)
        ax.set_xlabel(f"Observed {lab}", fontsize=7.5 * fs, color=INK)
        ax.set_ylabel(f"Predicted {lab}", fontsize=7.5 * fs, color=INK)

    ax = axes[1, 2]
    for g in groups:
        for outcome, face in (("correct", GROUP_COLOR[g]), ("error", "none")):
            d = gt[(gt.group == g) & gt.stat.str.match(rf"rt_q\d\d_{outcome}$")]
            ax.errorbar(d.observed, d.pred_median, yerr=[d.pred_median - d.pred_lo95, d.pred_hi95 - d.pred_median],
                        fmt="o", ms=2.6 * fs, mfc=face, mec=GROUP_COLOR[g], ecolor=GROUP_COLOR[g],
                        elinewidth=0.6 * fs, lw=0)
    q = gt[gt.stat.str.startswith("rt_q")]
    lim = [np.nanmin(q[["observed", "pred_lo95"]].to_numpy()), np.nanmax(q[["observed", "pred_hi95"]].to_numpy())]
    ax.plot(lim, lim, color=INK, lw=0.6 * fs, ls="--", zorder=0)
    ax.set_xlabel("Observed RT quantile (s)", fontsize=7.5 * fs, color=INK)
    ax.set_ylabel("Predicted RT quantile (s)", fontsize=7.5 * fs, color=INK)

    for k, ax in enumerate(axes.ravel()):
        _style(ax, fs)
        ax.text(-0.26, 1.10, PANEL_LETTERS[k], transform=ax.transAxes, fontsize=10 * fs, fontweight="bold",
                color=INK, va="top", ha="left")
    fig.tight_layout(h_pad=1.9 * fs, w_pad=1.6 * fs)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=600, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def caption(meta, R, n_units, n_owners, display, counts, timeouts, n_sim) -> str:
    unit = "subject" if meta["species"] == "human" else "session"
    draw = ("each unit's own posterior p(theta_i | cohort) (per-unit head; draws independent across units)"
            if meta["mode"] == "unit" else
            "the population: phi ~ p(phi | cohort), then a new theta for every unit position from the group model")
    stage = f", {meta['stage']} stage" if meta["species"] == "marmoset" else ""
    groups = ", ".join(f"{display[g]} n={counts[g]}" for g in counts)
    return (
        f"Posterior-predictive check, {meta['species']}{stage} ({groups}; {n_units} {unit}s"
        + (f" from {n_owners} animals" if meta["species"] != "human" else "") + "). "
        f"{R} replicate datasets, parameters drawn from {draw}. Each {unit} is re-simulated on its recorded "
        "stimulus and trial sequence, with the model's own choices driving the history term. "
        "(A) log-RT density, observed (line) and 95% predictive band. "
        "(B) group accuracy and (C) probability of repeating the previous choice after a correct or an error "
        "trial: observed (diamond), predictive median (tick) and 95% interval (bar); every subject/animal "
        "weighted equally. "
        f"(D) per-{unit} accuracy and (E) per-{unit} median RT, observed vs predictive mean with 95% interval. "
        "(F) pooled RT quantiles (0.1, 0.3, 0.5, 0.7, 0.9) of correct (filled) and error (open) trials, observed "
        "vs predictive median with 95% interval. Dashed lines: identity. "
        f"Simulated timeouts: {timeouts} of {n_sim} trials.\n")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def summarise(ppc_dir: str) -> None:
    obs, rt, ch, to, metas, files = load(ppc_dir)
    meta = metas[0]
    species = meta["species"]
    groups_order, display = SPECIES_GROUPS[species][:2]
    groups = [g for g in groups_order if g in set(obs["groups"])]
    us_obs = unit_stats(obs["rt"][None], obs["choice_right"][None], obs)
    us_sim = unit_stats(rt, ch, obs)

    tables = [group_table(obs, rt, ch, us_obs, us_sim, species, "group", obs["groups"])]
    if not np.array_equal(obs["groups"], obs["subgroups"]):
        tables.append(group_table(obs, rt, ch, us_obs, us_sim, species, "subgroup", obs["subgroups"]))
    gt = pd.concat(tables, ignore_index=True)
    gt.insert(0, "mode", meta["mode"])
    gt.insert(0, "stage", meta["stage"])
    gt.insert(0, "species", species)
    gt["R"] = len(rt)
    units = unit_table(obs, us_obs, us_sim)
    cov = coverage_table(units)
    dens, _ = rt_density(obs, rt, obs["groups"], float(meta["T_MAX"]))

    gt.to_csv(os.path.join(ppc_dir, "ppc_group.csv"), index=False)
    units.to_csv(os.path.join(ppc_dir, "ppc_units.csv"), index=False)
    cov.to_csv(os.path.join(ppc_dir, "ppc_coverage.csv"), index=False)
    dens.to_csv(os.path.join(ppc_dir, "ppc_rt_density.csv"), index=False)

    counts = {g: len(np.unique(obs["owners"][obs["groups"] == g])) for g in groups}
    make_figure(gt, units, dens, groups, display, counts, os.path.join(ppc_dir, "ppc"))
    with open(os.path.join(ppc_dir, "ppc_caption.txt"), "w") as f:
        f.write(caption(meta, len(rt), len(obs["n"]), len(np.unique(obs["owners"])), display, counts,
                        int(to.sum()), int(to.size)))
    with open(os.path.join(ppc_dir, "ppc_manifest.json"), "w") as f:
        json.dump({"fit_dir": meta["fit_dir"], "mode": meta["mode"], "species": species, "stage": meta["stage"],
                   "R": len(rt), "tasks": sorted(m["task"] for m in metas), "timeouts": int(to.sum()),
                   "data_inputs": meta["inputs"],
                   "files": {os.path.basename(p): sha256(p) for p in [os.path.join(ppc_dir, "observed.npz")] + files}},
                  f, indent=1)

    show = gt[(gt.grouping == "group") & gt.stat.isin(UNIT_STATS)]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(f"== {ppc_dir}  (R={len(rt)}, timeouts {int(to.sum())}/{to.size})")
        print(show[["group", "stat", "observed", "pred_median", "pred_lo95", "pred_hi95", "ppp"]].round(3).to_string(index=False))
        print(cov[cov.grouping == "group"].round(3).to_string(index=False))


def main() -> None:
    dirs = sys.argv[1:] or os.environ.get("PPC_DIRS", "").split(":")
    for d in [d for d in dirs if d]:
        summarise(d)


if __name__ == "__main__":
    main()
