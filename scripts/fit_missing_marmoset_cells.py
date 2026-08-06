#!/usr/bin/env python
"""Additively fit marmoset (animal, stage) cells that the standard pipeline skipped
because no single session reached the >=64-trial cutoff, but which DO have >=64
*pooled* trials across sessions.

The 266 already-fit cells are left untouched; this only writes new cell dirs and
re-derives the group-level CSVs/figures (unfiltered + FILTERED) from the enlarged
per-cell table. Uses the SAME data source, model, seed, and settings as the
original run (marmoset_data.csv.gz, lapse_noleak_ar) so the new cells are
comparable to the existing ones.

The only methodological change for the NEW cells: sessions are pooled without the
per-session >=64 gate (min_trials=1), then a >=64 pooled floor is applied. Existing
cells keep their original per-session>=64-pooled data.

Usage:
    ANIMALS="Poseidon,Brook,Stanley,Nathanial" python scripts/fit_missing_marmoset_cells.py
"""
from __future__ import annotations
import os, sys
os.environ.setdefault("MODEL_NAME", "lapse_noleak_ar")  # match the marmoset checkpoint

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
import fit_all_marmosets_all_stages as F
import recompute_filtered_tests as R

OUTDIR = "group_outputs_ar_120k"
MIN_POOLED = 64
ANIMALS = [a.strip() for a in os.environ.get(
    "ANIMALS", "Poseidon,Brook,Stanley,Nathanial").split(",") if a.strip()]
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    sim_fn, prior, _pn, _tag, ar = F.select_model(F.MODEL_NAME)
    assert ar, "expected an autoregressive model for the marmoset fits"
    if hasattr(prior, "to"):
        prior.to(torch.device(device))
    de, emb, saved_cfg, _T = F.load_npe_decoupled(
        os.path.join(F.MODEL_DIR, F.MODEL_FILE), prior_theta=prior, device=device)
    posterior = F.DirectPosterior(posterior_estimator=de, prior=prior, device=device)
    return sim_fn, emb, posterior, ar


def fit_cell(animal, group, stage, sim_fn, emb, posterior, ar):
    P = F.max_num_pulses()
    trial_dim = F.trial_feature_dim(P, ar=ar)
    # pool ALL sessions (min_trials=1) — these cells have no single >=64 session
    sessions, _meta = F.load_marmoset_sessions(
        csv_path=F.DATA_PATH, animal=animal, stage=stage,
        log_rt=bool(F.cfg.LOG_RT_MANUALLY), seed=F.SEED,
        autoregressive=ar, min_trials=1)
    if not sessions:
        print(f"  [skip] {animal}/{stage}: no sessions"); return None
    all_trials = torch.cat([x.reshape(-1, trial_dim) for x in sessions], dim=0)
    total_n = all_trials.shape[0]
    if total_n < MIN_POOLED:
        print(f"  [skip] {animal}/{stage}: pooled {total_n} < {MIN_POOLED}"); return None

    x_combined = all_trials.reshape(1, -1).to(device, dtype=torch.float32)
    cell_dir = os.path.join(OUTDIR, "animals", animal, stage)
    os.makedirs(cell_dir, exist_ok=True)
    with torch.no_grad():
        x_emb = emb(x_combined)
    samples = posterior.sample((F.N_POST,), x=x_emb,
                               show_progress_bars=False).detach().cpu().numpy()
    np.save(os.path.join(cell_dir, "posterior_combined.npy"), samples)
    mean_vec, std_vec = samples.mean(0), samples.std(0)

    with open(os.path.join(cell_dir, "summary.txt"), "w") as f:
        f.write(f"Animal: {animal}  Group: {group}  Stage: {stage}\n")
        f.write(f"N sessions: {len(sessions)}  Total trials: {total_n}  "
                f"[POOLED across sessions; no per-session >=64 gate]\n\n")
        for d, name in enumerate(F.PARAM_NAMES):
            f.write(f"  {name:8s}: mean={mean_vec[d]:.4f}  std={std_vec[d]:.4f}  "
                    f"[{np.percentile(samples[:,d],5):.4f}, "
                    f"{np.percentile(samples[:,d],95):.4f}]\n")

    if stage in F.PPC_STAGES:
        try:
            real = F._extract_real(x_combined.cpu(), P, autoregressive=ar)
            sim = F.simulate_from_posterior(
                samples, F.N_PPC, T=int(F.cfg.NUM_TRIALS_OBS), P=P,
                p_success=F.STAGE_P_SUCCESS.get(stage, float(F.cfg.P_SUCCESS)),
                device="cpu", simulate_batch_fn=sim_fn, autoregressive=ar)
            F.plot_ppc(real, sim,
                       label=f"{animal} ({group}, stage={stage}, {total_n} trials, POOLED)",
                       outpath=os.path.join(cell_dir, "ppc_combined.png"), n_ppc=F.N_PPC)
        except Exception as e:
            print(f"  [warn] PPC failed {animal}/{stage}: {e}")

    print(f"  [ok]  {animal:12s} {stage:11s} {group:6s} pooled_n={total_n:5d} "
          f"sessions={len(sessions):2d} means=["
          + ", ".join(f"{v:.3f}" for v in mean_vec) + "]")
    row = dict(animal=animal, group=group, stage=stage,
               n_sessions=len(sessions), n_trials=int(total_n))
    for i, name in enumerate(F.PARAM_NAMES):
        row[name] = float(mean_vec[i]); row[f"{name}_sd"] = float(std_vec[i])
    return row


def main():
    torch.manual_seed(F.SEED); np.random.seed(F.SEED)
    sim_fn, emb, posterior, ar = load_model()

    d = pd.read_csv(F.DATA_PATH, compression="infer",
                    usecols=["name", "group", "stage"], low_memory=False)
    d = d[d["name"].isin(ANIMALS) & d["stage"].isin(F.ALL_STAGES)]
    cells = d.drop_duplicates().sort_values(["name", "stage"])

    print(f"Fitting missing pooled cells for {ANIMALS} on {device} "
          f"(model={F.MODEL_FILE})\n")
    new_rows = []
    for _, r in cells.iterrows():
        a, g, s = r["name"], r["group"], r["stage"]
        if os.path.exists(f"{OUTDIR}/animals/{a}/{s}/posterior_combined.npy"):
            continue
        row = fit_cell(a, g, s, sim_fn, emb, posterior, ar)
        if row is not None:
            new_rows.append(row)

    if not new_rows:
        print("No new cells fit."); return
    print(f"\nFit {len(new_rows)} new cells.")

    # ---- merge into per-cell table (new cells win on any collision) ----
    means_csv = f"{OUTDIR}/all_animals_all_stages.csv"
    df = pd.read_csv(means_csv)
    new_df = pd.DataFrame(new_rows)
    key = ["animal", "stage"]
    df = df[~df.set_index(key).index.isin(new_df.set_index(key).index)]
    df = pd.concat([df, new_df], ignore_index=True).sort_values(
        ["group", "animal", "stage"]).reset_index(drop=True)
    df.to_csv(means_csv, index=False)
    print(f"Updated {means_csv}: {len(df)} cells, "
          f"per-stage n = {df.groupby('stage')['animal'].nunique().to_dict()}")

    # ---- regenerate group-level outputs (unfiltered) ----
    F.per_stage_group_tests(df).to_csv(f"{OUTDIR}/per_stage_group_tests.csv", index=False)
    tests_xc = F.cross_condition_mixed_anova(df)
    tests_xc.to_csv(f"{OUTDIR}/cross_condition_tests.csv", index=False)
    F.plot_stage_x_group_lines(df, F.ALL_STAGES, tests_xc,
                               f"{OUTDIR}/stage_x_group_lines.png")
    F.plot_stage_x_group_violins(df, F.ALL_STAGES,
                                 f"{OUTDIR}/stage_x_group_violins.png")
    for stage in sorted(df["stage"].unique()):
        sub = df[df["stage"] == stage]
        if len(sub) < 4:
            continue
        sd = os.path.join(OUTDIR, "per_stage", stage); os.makedirs(sd, exist_ok=True)
        ts = F.per_stage_group_tests(sub)
        ts = ts[ts["stage"] == stage].reset_index(drop=True) if "stage" in ts else ts
        F.plot_group_boxstrip(sub, ts, os.path.join(sd, "group_box_strip.png"),
                              title_suffix=f"— stage {stage}")
        F.plot_pairgrid(sub, os.path.join(sd, "group_pairgrid.png"))
        F.plot_per_animal_bars(sub, os.path.join(sd, "per_animal_bars.png"))

    # ---- FILTERED (marmoset discard list is a no-op, but keep files in sync) ----
    marm_f = df[~df["animal"].isin(R.DISCARD_MARMOSETS)].copy()
    R.per_stage_group_tests(marm_f, groups=["WT", "Shank3"]).to_csv(
        f"{OUTDIR}/per_stage_group_tests_FILTERED.csv", index=False)
    tests_xc_f = R.cross_condition_anova(marm_f)
    tests_xc_f.to_csv(f"{OUTDIR}/cross_condition_tests_FILTERED.csv", index=False)
    marm_f.to_csv(f"{OUTDIR}/all_animals_all_stages_FILTERED.csv", index=False)
    F.plot_stage_x_group_lines(marm_f, F.ALL_STAGES, tests_xc_f,
                               f"{OUTDIR}/stage_x_group_lines_FILTERED.png")
    F.plot_stage_x_group_violins(marm_f, F.ALL_STAGES,
                                 f"{OUTDIR}/stage_x_group_violins_FILTERED.png")

    # ---- refresh manifest counts ----
    import json
    mpath = f"{OUTDIR}/manifest.json"
    man = json.load(open(mpath))
    man["n_cells_fit"] = int(len(df))
    man["n_animals"] = int(df["animal"].nunique())
    man["per_stage_n"] = {k: int(v) for k, v in
                          df.groupby("stage")["animal"].nunique().to_dict().items()}
    man["per_group_n"] = {k: int(v) for k, v in
                          df.groupby("group")["animal"].nunique().to_dict().items()}
    man["pooled_cells_note"] = (
        f"{len(new_rows)} cells for {ANIMALS} fit from POOLED sessions "
        f"(pooled>=64, no per-session gate); all other cells use per-session>=64.")
    json.dump(man, open(mpath, "w"), indent=2)
    print(f"Updated manifest: n_cells_fit={man['n_cells_fit']}, "
          f"n_animals={man['n_animals']}, per_stage_n={man['per_stage_n']}")


if __name__ == "__main__":
    main()
