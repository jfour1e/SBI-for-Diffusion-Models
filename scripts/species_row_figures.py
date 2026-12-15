#!/usr/bin/env python
"""Three-species row figures: accuracy, drift rate v, and fraction meeting the learning criterion.

Per-subject values and group tests are read from the existing figures_behaviour/ and
figures_model/ bundles; their source hashes are checked against those manifests.

Usage: .venv/bin/python scripts/species_row_figures.py
Out:   figures_species/{accuracy,v,learning_criterion}_by_species.{png,svg,pdf}
       + _caption.txt, _values.csv, manifest.json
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
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from model_param_figures import (  # noqa: E402
    AXIS, GROUP_COLOR, INK, PARAM_LABEL, SPECIES_GROUPS, SUBJECT_COL, SURFACE, sha256, stars,
)

OUTDIR = os.environ.get("OUTDIR", os.path.join(ROOT, "figures_species"))
FONT_SCALE = float(os.environ.get("FONT_SCALE", 1.6))
SPECIES = ["marmoset", "mouse", "human"]
SPECIES_NAME = {"marmoset": "Marmoset", "mouse": "Mouse", "human": "Human"}
PANEL_LETTERS = "ABC"

FINAL = os.path.join(ROOT, "ALLspecies_trials_FINAL.csv")
MOUSE_COHORT = os.path.join(ROOT, "mouse_cohort_62.csv")
GEODE = os.path.join(ROOT, "geode_trials_clean2_filtered_allspecies_format.csv")
HUMAN_ACC_PCT, HUMAN_MIN_TRIALS = 62, 150


def _rc():
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})


def _style(ax, fs):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.6 * fs)
    ax.grid(False)
    ax.tick_params(axis="y", labelsize=6.5 * fs, colors=INK, length=2.5 * fs, width=0.6 * fs)
    ax.tick_params(axis="x", length=0)


def _letter(ax, k, fs):
    ax.text(-0.26, 1.10, PANEL_LETTERS[k], transform=ax.transAxes, fontsize=10 * fs,
            fontweight="bold", color=INK, va="top", ha="left")


def _save(fig, name):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(OUTDIR, f"{name}.{ext}"), dpi=600, facecolor=SURFACE,
                    bbox_inches="tight")
    plt.close(fig)


def load_measure(species: str, measure: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(per-subject frame with `group` + `value`, tests rows for `measure`, manifest)."""
    groups, _ = SPECIES_GROUPS[species]
    if measure == "accuracy":
        bundle = os.path.join(ROOT, "figures_behaviour")
        man = json.load(open(os.path.join(bundle, f"{species}_manifest.json")))
        df = pd.read_csv(os.path.join(bundle, f"{species}_per_subject.csv"))
        df = df.rename(columns={"subject": "id", "accuracy": "value"})
        tests = pd.read_csv(os.path.join(bundle, f"{species}_tests.csv"))
        tests = tests[tests.measure == measure]
    else:
        bundle = os.path.join(ROOT, "figures_model")
        man = json.load(open(os.path.join(bundle, f"{species}_manifest.json")))
        if sha256(man["source_csv"]) != man["source_sha256"]:
            raise SystemExit(f"{man['source_csv']} changed since {species}_params was drawn")
        df = pd.read_csv(man["source_csv"])
        if man["stage"]:
            df = df[df.stage == man["stage"]]
        if man.get("restrict_subjects"):
            keep = pd.read_csv(man["restrict_subjects"])
            col = SUBJECT_COL[species] if SUBJECT_COL[species] in keep else keep.columns[0]
            df = df[df[SUBJECT_COL[species]].isin(set(keep[col]))]
        df = df.rename(columns={SUBJECT_COL[species]: "id", measure: "value"})
        tests = pd.read_csv(os.path.join(bundle, f"{species}_tests.csv"))
        tests = tests[tests.param == measure]
    df = df[df.group.isin(groups)][["id", "group", "value"]].dropna()
    counts = df.group.value_counts().reindex(groups).to_dict()
    if counts != man["per_group_n"]:
        raise SystemExit(f"{species} {measure}: counts {counts} != manifest {man['per_group_n']}")
    return df, tests, man


def sig_pairs(tests: pd.DataFrame, groups: list[str]) -> list[tuple[int, int, str]]:
    """Bracket list (i, j, label) from a tests frame, same rules as model_param_figures."""
    if len(groups) == 2:
        om = tests[tests.role == "omnibus"].iloc[0]
        if om.test_family == "hierarchical":
            return [(0, 1, "*")] if bool(om.excludes_zero) else []
        return [(0, 1, stars(om.p_reported))] if om.p_reported < 0.05 else []
    ph = tests[(tests.role == "posthoc") & (tests.p_reported < 0.05)]
    out = []
    for _, r in ph.iterrows():
        gi, gj = r.comparison.split(" vs ")
        out.append((groups.index(gi), groups.index(gj), stars(r.p_reported)))
    return sorted(out, key=lambda t: abs(t[1] - t[0]))


def _brackets(ax, sig, fs):
    if not sig:
        return
    lo, hi = ax.get_ylim()
    step = (hi - lo) * 0.13
    for n, (i, j, lab) in enumerate(sig):
        y = hi + step * n + step * 0.25
        ax.plot([i, i, j, j], [y, y + step * .16, y + step * .16, y], lw=0.7 * fs,
                color=INK, clip_on=False)
        ax.text((i + j) / 2, y + step * .20, lab, ha="center", va="bottom",
                fontsize=8 * fs, color=INK)
    ax.set_ylim(lo, hi + step * (len(sig) + 0.35))


def condition_label(species: str, man: dict) -> str:
    if species == "human":
        return SPECIES_NAME[species]
    stage = man.get("stage_label") or man.get("condition")
    stage = {"randomProb": "Variable probability"}.get(stage, stage).replace("-", ":")
    return f"{SPECIES_NAME[species]}, {stage}"


def swarm_row(measure: str, ylabel: str, fs: float) -> tuple[pd.DataFrame, list[dict]]:
    _rc()
    fig, axes = plt.subplots(1, 3, figsize=(7.2 * fs ** 0.55, 2.6 * fs ** 0.55),
                             gridspec_kw={"width_ratios": [2, 3, 3]})
    fig.patch.set_facecolor(SURFACE)
    rows, mans = [], []
    for k, (ax, sp) in enumerate(zip(axes, SPECIES)):
        groups, display = SPECIES_GROUPS[sp]
        df, tests, man = load_measure(sp, measure)
        mans.append({"species": sp, "manifest": man})
        _style(ax, fs)
        _letter(ax, k, fs)
        if measure == "accuracy":
            ax.axhline(0.5, color=INK, lw=0.5 * fs, ls=(0, (3, 3)), zorder=0)
        sns.swarmplot(data=df, x="group", y="value", order=groups, hue="group",
                      hue_order=groups, palette={g: GROUP_COLOR[g] for g in groups}, ax=ax,
                      size=2.8 * fs ** 0.7, alpha=0.9, linewidth=0, legend=False)
        for i, g in enumerate(groups):
            ax.hlines(df.loc[df.group == g, "value"].mean(), i - 0.30, i + 0.30, color=INK,
                      lw=1.4 * fs, zorder=10)
        n = df.group.value_counts()
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{display[g]}\n(n={n[g]})" for g in groups], fontsize=6.8 * fs,
                           color=INK)
        ax.set_xlabel(condition_label(sp, man), fontsize=7.5 * fs, color=INK,
                      labelpad=3 * fs)
        ax.set_ylabel(ylabel if k == 0 else "", fontsize=7.5 * fs, color=INK)
        _brackets(ax, sig_pairs(tests, groups), fs)
        if measure == "accuracy":
            ax.set_yticks([t for t in ax.get_yticks() if 0.5 <= t <= 1.0 + 1e-9])
        rows.append(df.assign(species=sp))
        for _, r in tests.iterrows():
            mans[-1].setdefault("tests", []).append(
                {c: (None if pd.isna(r[c]) else r[c]) for c in
                 ("test", "comparison", "p_reported", "signif", "effect", "effect_size")
                 if c in r})
    fig.tight_layout(w_pad=1.6 * fs)
    _save(fig, f"{measure}_by_species")
    return pd.concat(rows), mans


def learning_counts() -> pd.DataFrame:
    """Per species x group: subjects entering the task and subjects meeting the criterion."""
    f = pd.read_csv(FINAL, usecols=["specie", "name", "group", "passes_our_acc_trial_QC"],
                    low_memory=False)
    a = f.groupby(["specie", "name"]).agg(group=("group", "first"),
                                          qc=("passes_our_acc_trial_QC", "first")).reset_index()
    rows = []
    marm = a[a.specie == "Marmoset"]
    for g in SPECIES_GROUPS["marmoset"][0]:
        d = marm[marm.group == g]
        rows.append(("marmoset", g, len(d), int(d.qc.astype(bool).sum())))

    mouse = a[a.specie == "Mouse"]
    kept = set(pd.read_csv(MOUSE_COHORT, usecols=["name"]).name)
    if kept != set(mouse[mouse.qc.astype(bool)].name):
        raise SystemExit("mouse_cohort_62.csv disagrees with passes_our_acc_trial_QC")
    for g in SPECIES_GROUPS["mouse"][0]:
        d = mouse[mouse.group == g]
        rows.append(("mouse", g, len(d), int(d.name.isin(kept).sum())))

    h = pd.read_csv(GEODE, usecols=["name", "geoID", "group", "outcome"], low_memory=False)
    v = (h.assign(correct=h.outcome == "correct").groupby("name")
          .agg(geoID=("geoID", "first"), group=("group", "first"),
               n=("correct", "size"), k=("correct", "sum")).reset_index())
    v["acc_ok"] = v.k * 100 >= HUMAN_ACC_PCT * v.n
    v["len_ok"] = v.n >= HUMAN_MIN_TRIALS
    v["q"] = v.acc_ok & v.len_ok
    p = v.groupby("geoID").agg(group=("group", "first"), passed=("q", "any"),
                               any_len=("len_ok", "any"))
    if p.passed.sum() != len(pd.read_csv(os.path.join(ROOT, "human_cohort_geode_171.csv"),
                                         usecols=["name"]).name.unique()):
        raise SystemExit("human criterion does not reproduce human_cohort_geode_171.csv")
    for g in SPECIES_GROUPS["human"][0]:
        d = p[p.group == g]
        rows.append(("human", g, len(d), int(d.passed.sum()),
                     int((~d.passed & ~d.any_len).sum())))
    out = pd.DataFrame(rows, columns=["species", "group", "n_total", "n_passed",
                                      "n_failed_no_full_visit"])
    out["frac_passed"] = out.n_passed / out.n_total
    return out


CRITERION = {
    "marmoset": "at least one engaged session (>= 62% correct over >= 50 responded trials)",
    "mouse": "> 70% correct over the last 200 trials of the 100:0 stage",
    "human": f"a visit with >= {HUMAN_ACC_PCT}% correct (omissions wrong) and "
             f">= {HUMAN_MIN_TRIALS} trials",
}


def learning_figure(t: pd.DataFrame, fs: float) -> None:
    _rc()
    fig, axes = plt.subplots(1, 3, figsize=(7.2 * fs ** 0.55, 2.6 * fs ** 0.55),
                             gridspec_kw={"width_ratios": [2, 3, 3]}, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for k, (ax, sp) in enumerate(zip(axes, SPECIES)):
        groups, display = SPECIES_GROUPS[sp]
        d = t[t.species == sp].set_index("group").reindex(groups)
        _style(ax, fs)
        _letter(ax, k, fs)
        x = np.arange(len(groups))
        ax.bar(x, d.frac_passed, width=0.62, color=[GROUP_COLOR[g] for g in groups],
               edgecolor="none", zorder=2)
        ax.bar(x, 1 - d.frac_passed, bottom=d.frac_passed, width=0.62, color="none",
               edgecolor=[GROUP_COLOR[g] for g in groups], linewidth=0.7 * fs, zorder=2)
        for i, g in enumerate(groups):
            ax.text(i, 1.03, f"{d.loc[g, 'n_passed']}/{d.loc[g, 'n_total']}", ha="center",
                    va="bottom", fontsize=6.3 * fs, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([display[g] for g in groups], fontsize=6.8 * fs, color=INK)
        ax.set_xlabel(SPECIES_NAME[sp], fontsize=7.5 * fs, color=INK, labelpad=3 * fs)
        ax.set_ylim(0, 1.14)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_xlim(-0.6, len(groups) - 0.4)
        if k == 0:
            ax.set_ylabel("fraction meeting criterion", fontsize=7.5 * fs, color=INK)
    fig.tight_layout(w_pad=1.6 * fs)
    _save(fig, "learning_criterion_by_species")


def swarm_caption(measure: str, mans: list[dict]) -> str:
    what = {"accuracy": "Observed accuracy (P(correct))",
            "v": "Evidence per pulse v (posterior mean of the per-subject NPE fit)"}[measure]
    L = [f"{what} by group, one panel per species. Y-axes are independent: the species run "
         "different task timescales and the panels are not meant to be compared across species.",
         "", "Each point is one subject; the bar is the group mean. Brackets repeat the tests "
         "of the per-species figure each panel is taken from:"]
    for m in mans:
        man = m["manifest"]
        src = man.get("source_csv")
        L.append(f"  {m['species']}: {condition_label(m['species'], man)}; source {src}")
        for r in m.get("tests", []):
            if r["test"] and "p_reported" in r and r["p_reported"] is not None:
                eff = (f", {r['effect']} = {r['effect_size']:.3f}"
                       if r.get("effect_size") is not None else "")
                L.append(f"      {r['test']}, {r['comparison']}: p = {r['p_reported']:.3g} "
                         f"({r['signif']}){eff}")
    if measure == "v":
        L += ["", "Marmoset v: the asterisk is the session-level two-stage hierarchical "
              "contrast (95% CrI excludes zero), as in figures_model/marmoset_params; the "
              "points are one posterior mean per animal."]
    L += ["", "Uncorrected across measures. * p < 0.05, ** p < 0.01, *** p < 0.001."]
    return "\n".join(L)


def learning_caption(t: pd.DataFrame) -> str:
    L = ["Fraction of subjects meeting each species' learning / inclusion criterion, by group. "
         "Filled bar = met, outline = entered the task; numbers are met/entered.", ""]
    for sp in SPECIES:
        L.append(f"  {SPECIES_NAME[sp]}: {CRITERION[sp]}.")
        for _, r in t[t.species == sp].iterrows():
            L.append(f"      {r.group}: {r.n_passed}/{r.n_total} ({100 * r.frac_passed:.0f}%)")
    hum = t[t.species == "human"]
    L += ["", "The criteria differ by species and are not on comparable footing. Human "
          "denominators are GEO ids in geode_trials_clean2_filtered_allspecies_format.csv "
          "(FMR1, 16p and DYRK1A not shown); humans who failed only because no visit reached "
          f"{HUMAN_MIN_TRIALS} trials: "
          + ", ".join(f"{r.group} {int(r.n_failed_no_full_visit)}" for _, r in hum.iterrows()) + "."]
    return "\n".join(L)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    fs = FONT_SCALE
    manifest = {"script": os.path.relpath(__file__, ROOT),
                "run": datetime.now().isoformat(timespec="seconds"), "figures": {}}
    for measure, ylabel in [("accuracy", "P(correct)"), ("v", PARAM_LABEL["v"])]:
        vals, mans = swarm_row(measure, ylabel, fs)
        vals.to_csv(os.path.join(OUTDIR, f"{measure}_by_species_values.csv"), index=False)
        with open(os.path.join(OUTDIR, f"{measure}_by_species_caption.txt"), "w") as f:
            f.write(swarm_caption(measure, mans) + "\n")
        manifest["figures"][measure] = [
            {"species": m["species"], "source": m["manifest"].get("source_csv"),
             "source_sha256": m["manifest"].get("source_sha256"),
             "per_group_n": m["manifest"]["per_group_n"]} for m in mans]
        print(f"{measure}: " + "; ".join(f"{m['species']} {m['manifest']['per_group_n']}"
                                         for m in mans))

    t = learning_counts()
    t.to_csv(os.path.join(OUTDIR, "learning_criterion_by_species_values.csv"), index=False)
    learning_figure(t, fs)
    with open(os.path.join(OUTDIR, "learning_criterion_by_species_caption.txt"), "w") as f:
        f.write(learning_caption(t) + "\n")
    manifest["figures"]["learning_criterion"] = {
        "inputs": {p: sha256(p) for p in (FINAL, MOUSE_COHORT, GEODE)},
        "criteria": CRITERION}
    with open(os.path.join(OUTDIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
