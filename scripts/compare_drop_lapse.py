#!/usr/bin/env python
"""Compare stage-2 contrasts between pairs of output directories (default: 7d vs 6d without p_lapse).

Usage
-----
    PYTHONPATH=src python scripts/compare_drop_lapse.py
    PYTHONPATH=src python scripts/compare_drop_lapse.py \
        --tags old,new human=hierarchical/human_v2ann_student_t,hierarchical/human_v2ann_student_t_fixed
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

PAIRS = {
    "human": ("hierarchical/human_v2ann_student_t", "hierarchical/human_v2ann_6d"),
    "marmoset": ("hierarchical/marmoset_v2ann2_student_t", "hierarchical/marmoset_v2ann2_6d"),
}
KEEP = ["a0", "v", "B", "tau", "w_corr", "w_err"]
TABLES = [
    ("group_mean_contrasts.csv", ["group", "reference", "param"], "mean"),
    ("variability_contrasts.csv", ["group", "reference", "param", "level"], "variability"),
    ("per_stage_contrasts.csv", ["group", "reference", "stage", "param"], "per-stage"),
]


def _load(d, fname, keys):
    p = os.path.join(d, fname)
    if not os.path.exists(p):
        return None
    t = pd.read_csv(p)
    t = t[t["param"].isin(KEEP)]
    return t.set_index(keys).sort_index()


def main(pairs: dict | None = None, tags: tuple[str, str] = ("7d", "6d")) -> int:
    rc = 0
    ta, tb = tags
    for sp, (d7, d6) in (pairs or PAIRS).items():
        print("#" * 78)
        print(f"# {sp}:  {ta} = {d7}")
        print(f"#         {tb} = {d6}")
        if not os.path.isdir(d6):
            print(f"  {tb} arm not present yet -- skipping")
            rc = 1
            continue
        m7, m6 = (json.load(open(os.path.join(d, "manifest.json"))) for d in (d7, d6))
        print(f"  units {m7['n_units']} -> {m6['n_units']}   dropped={m6.get('drop_params')}")
        for d, tag in ((d7, ta), (d6, tb)):
            g = pd.read_csv(os.path.join(d, "diagnostics.csv"))
            rh = g["r_hat"].max() if "r_hat" in g else float("nan")
            es = g["ess_bulk"].min() if "ess_bulk" in g else float("nan")
            print(f"    {tag}: max r_hat={rh:.4f}  min ess_bulk={es:.0f}")

        for fname, keys, lbl in TABLES:
            t7, t6 = _load(d7, fname, keys), _load(d6, fname, keys)
            if t7 is None or t6 is None:
                continue
            idx = t7.index.intersection(t6.index)
            if not len(idx):
                continue
            a, b = t7.loc[idx], t6.loc[idx]
            # shift in units of the first directory's posterior SD
            sd7 = (a["hi95"] - a["lo95"]) / (2 * 1.959964)
            shift = (b["median"] - a["median"]) / sd7.replace(0, np.nan)
            flip = a["excludes_zero"].astype(bool) != b["excludes_zero"].astype(bool)
            print(f"\n  --- {lbl}  ({len(idx)} contrasts)")
            print(f"      |shift| in {ta} posterior SDs:  median={shift.abs().median():.3f}  "
                  f"p90={shift.abs().quantile(0.9):.3f}  max={shift.abs().max():.3f}")
            print(f"      verdict changes: {int(flip.sum())}/{len(idx)}")
            if flip.any():
                rc = 1
                for k in a.index[flip.to_numpy()]:
                    r7, r6 = a.loc[k], b.loc[k]
                    print(f"        {str(k):46s} {ta}="
                          f"{'sig' if r7['excludes_zero'] else ' - '}"
                          f"({r7['median']:+.4f})  {tb}="
                          f"{'sig' if r6['excludes_zero'] else ' - '}({r6['median']:+.4f})")
            big = shift.abs().sort_values(ascending=False).head(3)
            for k, val in big.items():
                print(f"        largest shift {str(k):40s} {val:+.2f} SD  "
                      f"({a.loc[k,'median']:+.4f} -> {b.loc[k,'median']:+.4f})")
    return rc


def _parse_argv(argv: list[str]) -> tuple[dict | None, tuple[str, str]]:
    tags, pairs = ("7d", "6d"), {}
    it = iter(argv)
    for tok in it:
        if tok == "--tags":
            a, b = next(it).split(",")
            tags = (a, b)
        else:
            label, dirs = tok.split("=", 1)
            first, second = dirs.split(",")
            pairs[label] = (first, second)
    return (pairs or None), tags


if __name__ == "__main__":
    import sys
    raise SystemExit(main(*_parse_argv(sys.argv[1:])))
