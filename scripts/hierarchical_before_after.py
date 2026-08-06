#!/usr/bin/env python
"""Before/after table: every stage-2 contrast on the OLD cohort vs the CORRECTED one.

The human hierarchical result was computed on 206 subjects (ASD 145 / TD 51 / PMS 10). The
correct cohort — the one `ALLspecies_trials_FINAL.csv.gz` defines via
`passes_our_acc_trial_QC` — is 111 (ASD 71 / TD 33 / PMS 7). This script puts the two side
by side and marks, for every contrast, whether it SURVIVES.

"Survives" is deliberately strict and is decided on the corrected fit alone:
an effect survives iff its 95% CrI still excludes zero AND its median has the same sign.
A contrast that was credible before and is not now is a LOSS and is labelled as one; no
softening, no "trend toward". Contrasts that appear only in the corrected fit are labelled
NEW — they are not confirmations of anything and should be treated as newly generated
hypotheses, since they were not predicted in advance.

Usage
-----
    BEFORE=hierarchical/human_robust AFTER=hierarchical/human_final_robust \
        OUT=hierarchical/before_after python scripts/hierarchical_before_after.py
"""
from __future__ import annotations

import json
import os

import pandas as pd

BEFORE = os.environ.get("BEFORE", "hierarchical/human_robust")
AFTER = os.environ.get("AFTER", "hierarchical/human_final_robust")
OUT = os.environ.get("OUT", "hierarchical/before_after")

PARAM_ORDER = ["a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"]

# The five mean contrasts plus the variability claims that Task 3 put forward as the
# grant headline. Tracked explicitly so a disappearance cannot be lost in a big table.
HEADLINE = [
    ("mean", "ASD", "v", "ASD drift down"),
    ("mean", "ASD", "w_corr", "ASD post-correct bias up"),
    ("mean", "PMS", "v", "PMS drift down"),
    ("mean", "PMS", "B", "PMS boundary down"),
    ("mean", "PMS", "w_corr", "PMS post-correct bias up"),
    ("var", "PMS", "a0", "PMS between-subject variability in a0 (2-3x)"),
    ("var", "PMS", "v", "PMS between-subject variability in v (2-3x)"),
    ("var", "PMS", "tau", "PMS between-subject variability in tau (2-3x)"),
]


def _verdict(before_sig, after_sig, before_med, after_med):
    if before_sig and after_sig:
        return "SURVIVES" if (before_med * after_med) > 0 else "SIGN FLIP"
    if before_sig and not after_sig:
        return "LOST"
    if (not before_sig) and after_sig:
        return "NEW"
    return "n.s. both"


def _load(d, fname, keycols):
    p = os.path.join(d, fname)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    df = pd.read_csv(p)
    return df.set_index(keycols)


def build(kind: str) -> pd.DataFrame:
    if kind == "mean":
        fname, keys = "group_mean_contrasts.csv", ["group", "param"]
        extra = {}
    else:
        fname, keys = "variability_contrasts.csv", ["group", "param", "level"]
        extra = {"fold_change": "fold"}

    b = _load(BEFORE, fname, keys)
    a = _load(AFTER, fname, keys)
    rows = []
    for k in a.index:
        rb = b.loc[k] if k in b.index else None
        ra = a.loc[k]
        rec = {
            "kind": kind,
            "group": k[0], "param": k[1],
        }
        if kind == "var":
            rec["level"] = k[2]
        rec.update({
            "before_median": None if rb is None else float(rb["median"]),
            "before_lo95": None if rb is None else float(rb["lo95"]),
            "before_hi95": None if rb is None else float(rb["hi95"]),
            "before_sig": None if rb is None else bool(rb["excludes_zero"]),
            "after_median": float(ra["median"]),
            "after_lo95": float(ra["lo95"]),
            "after_hi95": float(ra["hi95"]),
            "after_sig": bool(ra["excludes_zero"]),
            "after_p_dir": float(ra["p_direction"]),
        })
        for src, dst in extra.items():
            rec[f"before_{dst}"] = None if rb is None else float(rb[src])
            rec[f"after_{dst}"] = float(ra[src])
        rec["verdict"] = _verdict(rec["before_sig"], rec["after_sig"],
                                  rec["before_median"] or 0.0, rec["after_median"])
        rows.append(rec)
    df = pd.DataFrame(rows)
    df["_p"] = df["param"].apply(lambda p: PARAM_ORDER.index(p) if p in PARAM_ORDER else 99)
    return df.sort_values(["group", "_p"]).drop(columns="_p").reset_index(drop=True)


def _n(d):
    with open(os.path.join(d, "manifest.json")) as f:
        m = json.load(f)
    return m.get("n_units"), m.get("group_counts")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    nb, gb = _n(BEFORE)
    na, ga = _n(AFTER)
    print(f"BEFORE {BEFORE}: n={nb} {gb}")
    print(f"AFTER  {AFTER}: n={na} {ga}\n")

    mean_df = build("mean")
    var_df = build("var")
    both = pd.concat([mean_df, var_df], ignore_index=True)
    both.to_csv(os.path.join(OUT, "before_after_contrasts.csv"), index=False)

    def fmt(df, cols):
        with pd.option_context("display.width", 250, "display.max_rows", 200):
            print(df[cols].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print("=== GROUP MEAN CONTRASTS (unconstrained units, vs TD) ===")
    fmt(mean_df, ["group", "param", "before_median", "before_lo95", "before_hi95",
                  "before_sig", "after_median", "after_lo95", "after_hi95", "after_sig",
                  "after_p_dir", "verdict"])
    print("\n=== BETWEEN-SUBJECT VARIABILITY CONTRASTS (log sigma ratio vs TD) ===")
    fmt(var_df, ["group", "param", "before_median", "before_fold", "before_sig",
                 "after_median", "after_fold", "after_sig", "after_p_dir", "verdict"])

    print("\n=== TASK 3 HEADLINE CLAIMS ===")
    lines = []
    for kind, grp, par, desc in HEADLINE:
        src = mean_df if kind == "mean" else var_df
        r = src[(src.group == grp) & (src.param == par)]
        if not len(r):
            lines.append((desc, "MISSING", "", ""))
            continue
        r = r.iloc[0]
        before = (f"{r.before_median:+.3f} [{r.before_lo95:+.3f},{r.before_hi95:+.3f}]"
                  f"{' *' if r.before_sig else ''}")
        after = (f"{r.after_median:+.3f} [{r.after_lo95:+.3f},{r.after_hi95:+.3f}]"
                 f"{' *' if r.after_sig else ''}")
        lines.append((desc, r.verdict, before, after))
    w = max(len(d) for d, *_ in lines)
    print(f"{'claim':{w}s}  {'verdict':10s}  {'n=206':30s}  n=111")
    for d, v, b, a in lines:
        print(f"{d:{w}s}  {v:10s}  {b:30s}  {a}")

    n_lost = sum(1 for _, v, _, _ in lines if v == "LOST")
    print(f"\n{n_lost} of {len(lines)} headline claims LOST on the corrected cohort.")

    pd.DataFrame(lines, columns=["claim", "verdict", "n206", "n111"]).to_csv(
        os.path.join(OUT, "headline_claims.csv"), index=False)
    print(f"\nWrote {OUT}/before_after_contrasts.csv and {OUT}/headline_claims.csv")


if __name__ == "__main__":
    main()
