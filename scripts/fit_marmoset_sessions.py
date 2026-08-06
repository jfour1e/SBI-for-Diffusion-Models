"""Stage 1 for marmosets: ONE amortized NPE posterior per SESSION (Task 4).

Why per-session
---------------
`scripts/fit_all_marmosets_all_stages.py` pools every session of an (animal, stage) cell
into a single observation, which makes session-to-session variability invisible and
inseparable from between-animal variability. The three-level hierarchical model of
HIERARCHICAL_PLAN.md needs the session level as its own level, so stage 1 fits sessions
INDIVIDUALLY. Nothing here pools.

This is amortized posterior evaluation only — NPE is NOT retrained. The checkpoint is the
same one behind `group_outputs_ar_120k_anylen`, so the per-session and per-cell analyses
stay commensurable (and so the reconciliation check below is meaningful).

Every session is fit, with NO trial floor. A short session yields a wide `S_tilde` and is
down-weighted automatically by the hierarchy; deleting it would throw away real
information. `n_trials` is recorded per session so a floor can be applied later as a
sensitivity analysis (`load_marmoset_session_units(min_trials=...)`) instead of being
baked in here.

Outputs (default OUTDIR=group_outputs_sessions)
----------------------------------------------
  animals/<animal>/<stage>/<session_datetime>/posterior.npy   (N_POST, D) natural space
  all_sessions.csv        one row per session + per-parameter posterior mean/sd
  sessions_stage1.csv     stage-1 summary per session (lam, PD, m_tilde, var_ratio)
  reconciliation.csv      per-cell check against the pooled per-cell run
  manifest.json           config, session counts, skips WITH REASONS, diagnostics

Usage
-----
    PYTHONUNBUFFERED=1 MODEL_NAME=lapse_noleak_ar N_POST=5000 SEED=0 \
      OUTDIR=group_outputs_sessions \
      .venv/bin/python scripts/fit_marmoset_sessions.py

    # diagnostics + reconciliation only, reusing posteriors already on disk
    SKIP_FIT=1 .venv/bin/python scripts/fit_marmoset_sessions.py
"""
from __future__ import annotations

import json
import os
import time
import traceback

import numpy as np
import pandas as pd
import torch

torch.distributions.Distribution.set_default_validate_args(False)

from sbi.inference.posteriors import DirectPosterior

import sbi_for_diffusion_models.hierarchical as H
from sbi_for_diffusion_models.data_simulator import trial_feature_dim
from sbi_for_diffusion_models.hierarchical.io import session_dirname
from sbi_for_diffusion_models.hierarchical.stage1 import gaussian_summary
from sbi_for_diffusion_models.hierarchical.transforms import to_unconstrained
from sbi_for_diffusion_models.load_marmoset import load_marmoset_sessions
from sbi_for_diffusion_models.mnpe import load_npe_decoupled
from sbi_for_diffusion_models.model_specs import select_model
from sbi_for_diffusion_models.models.rt_choice_model import max_num_pulses
from sbi_for_diffusion_models.provenance import (
    assert_cohort, cohort_counts, file_provenance, parse_expect_groups,
)
from sbi_for_diffusion_models.run_config import RUN_CONFIG_PARAMS

cfg = RUN_CONFIG_PARAMS

# All six stages. Engagement is a covariate in stage 2, not a filter, which is what lets
# 60-40 stay in despite the flat 62% engagement bar being miscalibrated against its ~60%
# task ceiling.
ALL_STAGES = ["100-0", "90-10", "80-20", "70-30", "60-40", "randomProb"]

STAGES     = [s.strip() for s in os.environ.get("STAGES", ",".join(ALL_STAGES)).split(",")
              if s.strip()]
N_POST     = int(os.environ.get("N_POST", "5000"))
SEED       = int(os.environ.get("SEED", "0"))
OUTDIR     = os.environ.get("OUTDIR", "group_outputs_sessions")
MODEL_DIR  = os.path.expanduser(os.environ.get("MODEL_DIR", "models"))
MODEL_NAME = os.environ.get("MODEL_NAME", "lapse_noleak_ar")
DATA_PATH  = os.environ.get(
    "DATA_PATH", "/projectnb/ssmsvi/rsenne/data_marmoset/marmoset_data.csv.gz"
)
ENGAGEMENT_CSV = os.environ.get(
    "ENGAGEMENT_CSV",
    "for_ryan_2026-07-26/for_ryan_2026-07-26/marmoset_session_engagement.csv",
)
# No trial floor: every session is fit. Kept as an env knob only so a sensitivity run can
# be reproduced from the command line; the default is the one the plan calls for.
MIN_TRIALS = int(os.environ.get("MIN_TRIALS", "0"))
ANIMALS_FILTER = os.environ.get("ANIMALS", "").strip()
# Pooled per-cell run to reconcile against (acceptance criterion 2).
REF_OUTDIR = os.environ.get("REF_OUTDIR", "group_outputs_ar_120k_anylen")
SKIP_FIT = os.environ.get("SKIP_FIT", "0") not in ("0", "", "false", "False")
# Degeneracy threshold: |m_tilde - mu0| / sigma0 beyond this in ANY dimension.
DEGEN_SD = float(os.environ.get("DEGEN_SD", "12"))
# Rejection-sampling budget per session, see `sample_within_support`.
SAMPLE_BATCH = int(os.environ.get("SAMPLE_BATCH", "20000"))
MAX_DRAWS = int(os.environ.get("MAX_DRAWS", "4000000"))
# Below this many in-support draws a session's Gaussian summary is not trustworthy, so the
# session is omitted (loudly, in the manifest) rather than fit on a handful of draws.
MIN_KEEP = int(os.environ.get("MIN_KEEP", "500"))

SPEC = H.MARMOSET_SPEC
if MODEL_NAME != SPEC.model_name:
    print(f"[warn] MODEL_NAME={MODEL_NAME!r} differs from the marmoset spec's "
          f"{SPEC.model_name!r}; stage-1 priors come from the spec.")


def _default_model_file(model_name: str) -> str:
    values = "_".join(f"{int(round(v * 100)):03d}" for v in cfg.P_SUCCESS_TRAIN_VALUES)
    return f"npe_{model_name}_mixed_{values}.pt"


MODEL_FILE = os.environ.get("MODEL_FILE", _default_model_file(MODEL_NAME))


def load_engagement(csv_path: str) -> dict[tuple[str, str, str], dict]:
    """(animal, stage, session_datetime) -> engagement label + responded accuracy.

    The `group` column of this file is deliberately ignored: genotype always comes from the
    trial-level data, so the per-session and per-cell runs carry identical group labels
    (this file spells it SHANK3, the trial data Shank3).
    """
    e = pd.read_csv(csv_path)
    need = {"name", "stage", "session_datetime", "engaged"}
    missing = need - set(e.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")
    if e["engaged"].dtype == object:
        e["engaged"] = (e["engaged"].astype(str).str.strip().str.lower()
                        .isin({"true", "1", "yes", "t"}))
    dup = e.duplicated(["name", "stage", "session_datetime"]).sum()
    if dup:
        raise ValueError(f"{csv_path} has {dup} duplicate (name, stage, session) rows")
    out = {}
    for r in e.itertuples():
        out[(str(r.name), str(r.stage), str(r.session_datetime))] = dict(
            engaged=bool(r.engaged),
            accuracy_responded=(float(r.accuracy) if "accuracy" in e.columns else np.nan),
        )
    print(f"Engagement labels: {len(e)} sessions, {int(e['engaged'].sum())} engaged "
          f"({e['engaged'].mean():.1%}) [{csv_path}]")
    return out


# --------------------------------------------------------------------------- fitting


@torch.no_grad()
def sample_within_support(
    posterior: DirectPosterior, x_emb: torch.Tensor, n_post: int,
) -> tuple[np.ndarray, float, int]:
    """`DirectPosterior.sample` with a hard budget, plus the acceptance rate.

    Identical in distribution to `posterior.sample((n_post,), x=x_emb)`: the same flow is
    the proposal and the same "inside the prior support" test accepts. The difference is
    that sbi's `accept_reject_sample` loops until it has `n_post` accepted draws, with no
    upper bound — and on a few marmoset sessions the flow puts essentially ZERO mass inside
    the prior support (measured: 0.000% acceptance on short, erratic sessions), where that
    loop never terminates. Per-cell pooling never hit this because pooled observations are
    long and ordinary; per-session fitting does.

    Returns (samples, acceptance_rate, n_drawn). Fewer than `n_post` samples come back when
    the budget runs out; the caller decides what to do with that, and records it.
    """
    from sbi.utils.sbiutils import within_support

    kept: list[torch.Tensor] = []
    n_kept = n_drawn = 0
    while n_kept < n_post and n_drawn < MAX_DRAWS:
        batch = min(SAMPLE_BATCH, MAX_DRAWS - n_drawn)
        cand = posterior.posterior_estimator.sample((batch,), condition=x_emb)
        cand = cand.reshape(batch, -1)
        ok = within_support(posterior.prior, cand)
        kept.append(cand[ok])
        n_kept += int(ok.sum())
        n_drawn += batch
    samples = (torch.cat(kept, dim=0)[:n_post].detach().cpu().numpy()
               if kept else np.zeros((0, 0), dtype=np.float32))
    return samples, (n_kept / max(n_drawn, 1)), n_drawn


def fit_cell_sessions(
    animal: str, group: str, stage: str,
    *, posterior: DirectPosterior, embedding_net: torch.nn.Module,
    device: str, outdir: str, autoregressive: bool,
    engagement: dict, param_names: list[str],
) -> tuple[list[dict], list[dict]]:
    """Fit every session of one (animal, stage) cell, individually.

    The CSV is read ONCE per cell here; the returned session list is then looped over.
    Re-reading it per session (2130 times) would be needlessly slow.
    """
    rows: list[dict] = []
    skips: list[dict] = []

    sessions, meta = load_marmoset_sessions(
        csv_path=DATA_PATH, animal=animal, stage=stage,
        log_rt=bool(cfg.LOG_RT_MANUALLY), seed=SEED,
        autoregressive=autoregressive, min_trials=MIN_TRIALS,
    )
    if not sessions:
        skips.append(dict(animal=animal, stage=stage, session_datetime=None,
                          reason="loader returned no sessions"))
        return rows, skips

    seen_dirs: dict[str, str] = {}
    for x, m in zip(sessions, meta):
        sess = str(m["session_datetime"])
        dname = session_dirname(sess)
        if dname in seen_dirs and seen_dirs[dname] != sess:
            raise RuntimeError(
                f"{animal}/{stage}: session keys {seen_dirs[dname]!r} and {sess!r} collide "
                f"on directory name {dname!r}"
            )
        seen_dirs[dname] = sess

        eng = engagement.get((animal, stage, sess))
        if eng is None:
            skips.append(dict(animal=animal, stage=stage, session_datetime=sess,
                              reason="no engagement label row"))
            continue

        x_in = x.reshape(1, -1).to(device, dtype=torch.float32)
        with torch.no_grad():
            x_emb = embedding_net(x_in)
        samples, acc_rate, n_drawn = sample_within_support(posterior, x_emb, N_POST)

        if len(samples) < MIN_KEEP:
            # NOT a silent skip: the session is omitted from all_sessions.csv and the
            # reason, with the measured acceptance rate, goes into the manifest.
            skips.append(dict(
                animal=animal, stage=stage, session_datetime=sess,
                n_trials=int(m["n_trials"]),
                reason=(f"NPE posterior leaks out of the prior support: only "
                        f"{len(samples)} of {n_drawn} draws were in support "
                        f"(acceptance {acc_rate:.3%} < the {MIN_KEEP}-draw minimum for a "
                        f"7x7 covariance)"),
            ))
            print(f"  [omit] {animal}/{stage}/{sess} n_trials={m['n_trials']}: "
                  f"acceptance {acc_rate:.3%}, only {len(samples)} in-support draws")
            continue

        sess_dir = os.path.join(outdir, "animals", animal, stage, dname)
        os.makedirs(sess_dir, exist_ok=True)
        np.save(os.path.join(sess_dir, "posterior.npy"), samples)

        n_bad = int((~np.isfinite(samples)).any(axis=1).sum())
        if n_bad:
            skips.append(dict(animal=animal, stage=stage, session_datetime=sess,
                              reason=f"{n_bad}/{len(samples)} non-finite posterior draws "
                                     f"(kept, flagged)"))
        if len(samples) < N_POST:
            skips.append(dict(
                animal=animal, stage=stage, session_datetime=sess,
                reason=(f"kept with only {len(samples)}/{N_POST} draws — acceptance "
                        f"{acc_rate:.3%} exhausted the {n_drawn}-draw budget"),
            ))

        row = dict(
            animal=animal, group=group, stage=stage, session_datetime=sess,
            session_dir=dname, n_trials=int(m["n_trials"]),
            accuracy=float(m["accuracy"]), rt_median=float(m["rt_median"]),
            engaged=bool(eng["engaged"]),
            accuracy_responded=float(eng["accuracy_responded"]),
            n_post=int(len(samples)), acceptance_rate=float(acc_rate),
            n_nonfinite_draws=n_bad,
        )
        mean_vec, std_vec = samples.mean(axis=0), samples.std(axis=0)
        for d, name in enumerate(param_names):
            row[name] = float(mean_vec[d])
            row[f"{name}_sd"] = float(std_vec[d])
        rows.append(row)

    return rows, skips


def run_fits() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    os.makedirs(OUTDIR, exist_ok=True)

    engagement = load_engagement(ENGAGEMENT_CSV)

    df_all = pd.read_csv(DATA_PATH, compression="infer",
                         dtype={"flashes_left": str, "flashes_right": str})
    df_filt = df_all[df_all["stage"].isin(STAGES)]
    if ANIMALS_FILTER:
        wanted = {a.strip() for a in ANIMALS_FILTER.split(",") if a.strip()}
        df_filt = df_filt[df_filt["name"].isin(wanted)]

    sess_index = (df_filt[["name", "group", "stage", "session_datetime"]]
                  .drop_duplicates())
    n_sessions_expected = len(sess_index)
    roster = (df_filt[["name", "group", "stage"]].drop_duplicates()
              .sort_values(["group", "name", "stage"]).reset_index(drop=True))
    if len(roster) == 0:
        raise RuntimeError(f"No (animal, stage) cells found for stages={STAGES}")
    print(f"Found {n_sessions_expected} sessions in {len(roster)} (animal, stage) cells "
          f"across {roster['name'].nunique()} animals, stages={STAGES}")

    # Every session we intend to fit must have an engagement label, or `engaged` would be
    # silently missing for it. Fail loudly here rather than mid-run.
    unlabelled = [k for k in
                  zip(sess_index["name"].astype(str), sess_index["stage"].astype(str),
                      sess_index["session_datetime"].astype(str))
                  if k not in engagement]
    if unlabelled:
        raise RuntimeError(
            f"{len(unlabelled)} sessions have no engagement label in {ENGAGEMENT_CSV} "
            f"(first few: {unlabelled[:5]})"
        )

    simulate_batch_fn, prior_theta, param_names_t, _tag, autoregressive = \
        select_model(MODEL_NAME)
    param_names = list(param_names_t)
    if hasattr(prior_theta, "to"):
        prior_theta.to(dev)
    model_path = os.path.join(MODEL_DIR, MODEL_FILE)
    print(f"\nLoading NPE from {model_path} on {device} "
          f"(MODEL_NAME={MODEL_NAME}, ar={autoregressive}) ...")
    de, embedding_net, saved_cfg, _T = load_npe_decoupled(
        model_path, prior_theta=prior_theta, device=device,
    )
    saved_ar = bool(getattr(saved_cfg, "AUTOREGRESSIVE", False))
    if saved_ar != autoregressive:
        raise RuntimeError(
            f"MODEL_NAME={MODEL_NAME!r} implies autoregressive={autoregressive}, but the "
            f"checkpoint at {model_path} was trained with AUTOREGRESSIVE={saved_ar}."
        )
    posterior = DirectPosterior(posterior_estimator=de, prior=prior_theta, device=device)
    P = max_num_pulses()
    print(f"P={P}, trial_dim={trial_feature_dim(P, ar=autoregressive)}, "
          f"N_POST={N_POST}, MIN_TRIALS={MIN_TRIALS} (0 = fit every session)")

    rows: list[dict] = []
    skips: list[dict] = []
    t0 = time.time()
    for i, r in roster.iterrows():
        animal, group, stage = str(r["name"]), str(r["group"]), str(r["stage"])
        try:
            cell_rows, cell_skips = fit_cell_sessions(
                animal, group, stage,
                posterior=posterior, embedding_net=embedding_net,
                device=device, outdir=OUTDIR, autoregressive=autoregressive,
                engagement=engagement, param_names=param_names,
            )
        except Exception as e:
            print(f"  [err] {animal} / {stage} failed:")
            traceback.print_exc()
            skips.append(dict(animal=animal, stage=stage, session_datetime=None,
                              reason=f"cell raised {e.__class__.__name__}: {e}"))
            continue
        rows.extend(cell_rows)
        skips.extend(cell_skips)
        el = time.time() - t0
        print(f"  [cell {i + 1}/{len(roster)}] {animal:14s} {stage:10s} group={group:6s} "
              f"sessions_fit={len(cell_rows):3d} total={len(rows):4d} "
              f"elapsed={el / 60:.1f}m", flush=True)

    if not rows:
        raise RuntimeError("No sessions produced posterior samples.")

    df = pd.DataFrame(rows).sort_values(["group", "animal", "stage", "session_datetime"])
    out_csv = os.path.join(OUTDIR, "all_sessions.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(df)} session rows -> {out_csv}")

    # Nothing may go missing silently: every expected session is either in the CSV or has
    # a skip entry naming it (or naming its whole cell).
    fit_keys = set(zip(df["animal"].astype(str), df["stage"].astype(str),
                       df["session_datetime"].astype(str)))
    explained_sessions = {(s["animal"], s["stage"], s["session_datetime"]) for s in skips}
    explained_cells = {(s["animal"], s["stage"]) for s in skips
                       if s["session_datetime"] is None}
    for k in zip(sess_index["name"].astype(str), sess_index["stage"].astype(str),
                 sess_index["session_datetime"].astype(str)):
        if k in fit_keys or k in explained_sessions or k[:2] in explained_cells:
            continue
        skips.append(dict(animal=k[0], stage=k[1], session_datetime=k[2],
                          reason="not fit and no reason recorded (INVESTIGATE)"))

    manifest = dict(
        task="Task 4 — marmoset per-session stage 1 (HIERARCHICAL_PLAN.md)",
        model_name=MODEL_NAME, model_dir=MODEL_DIR, model_file=MODEL_FILE,
        checkpoint=os.path.join(MODEL_DIR, MODEL_FILE),
        retrained=False, ppc=False,
        n_post=N_POST, seed=SEED, device=device,
        stages=STAGES, min_trials=MIN_TRIALS, pooled=False,
        data_path=DATA_PATH, engagement_csv=ENGAGEMENT_CSV,
        # Provenance: resolved path + size + mtime + content hash for every input, so a
        # result can always be traced to the exact bytes it came from. See
        # src/sbi_for_diffusion_models/provenance.py for why this is mandatory.
        inputs=[
            file_provenance(DATA_PATH, role="trials_csv"),
            file_provenance(ENGAGEMENT_CSV, role="engagement_csv"),
            file_provenance(os.path.join(MODEL_DIR, MODEL_FILE), role="npe_checkpoint"),
        ],
        animals_cohort=assert_cohort(
            cohort_counts(df.drop_duplicates("animal")["group"]),
            parse_expect_groups(os.environ.get("EXPECT_GROUPS", "Shank3=15,WT=34")),
            what="marmoset animal cohort",
        ),
        n_sessions_expected=int(n_sessions_expected),
        n_sessions_fit=int(len(df)),
        n_cells=int(len(roster)),
        n_animals=int(df["animal"].nunique()),
        per_stage_n=df.groupby("stage").size().to_dict(),
        per_group_n=df.groupby("group").size().to_dict(),
        per_stage_animals=df.groupby("stage")["animal"].nunique().to_dict(),
        n_engaged=int(df["engaged"].sum()),
        trials_median=float(df["n_trials"].median()),
        trials_min=int(df["n_trials"].min()),
        trials_max=int(df["n_trials"].max()),
        n_sessions_with_nonfinite_draws=int((df["n_nonfinite_draws"] > 0).sum()),
        sampling=dict(
            batch=SAMPLE_BATCH, max_draws=MAX_DRAWS, min_keep=MIN_KEEP,
            acceptance_median=float(df["acceptance_rate"].median()),
            acceptance_p10=float(df["acceptance_rate"].quantile(0.10)),
            acceptance_min=float(df["acceptance_rate"].min()),
            n_below_1pct=int((df["acceptance_rate"] < 0.01).sum()),
            n_short_of_n_post=int((df["n_post"] < N_POST).sum()),
            n_omitted_for_leakage=int(sum("leaks out of the prior support" in s["reason"]
                                          for s in skips)),
        ),
        skipped=skips,
        wall_minutes=float((time.time() - t0) / 60.0),
    )
    with open(os.path.join(OUTDIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"Sessions fit {len(df)}/{n_sessions_expected}; skipped {len(skips)}")


# ----------------------------------------------------------------------- diagnostics


def _degeneracy(units: list[H.UnitStats], prior, thresh: float) -> pd.DataFrame:
    """One row per unit: max |m_tilde - mu0| / sigma0 over dimensions, and which dim."""
    mu0, sd0 = prior.loc_arr, prior.scale_arr
    rows = []
    for u in units:
        dev = np.abs(u.m_tilde - mu0) / sd0
        j = int(np.argmax(dev))
        rows.append(dict(
            unit=u.unit, animal=u.meta["animal"], group=u.meta["group"],
            stage=u.meta["stage"], engaged=u.meta.get("engaged"),
            n_trials=u.meta["n_trials"], lam=u.lam, pd_full=u.pd_full,
            max_dev_prior_sd=float(dev[j]), max_dev_param=prior.param_names[j],
            degenerate=bool(dev.max() > thresh),
        ))
    return pd.DataFrame(rows)


def diagnostics(outdir: str) -> tuple[dict, list[H.UnitStats]]:
    prior = SPEC.prior()
    units = H.load_marmoset_session_units(outdir, SPEC)
    print(f"\nLoaded {len(units)} session units for stage-1 diagnostics "
          f"(mode=adaptive, robust={H.ROBUST_DEFAULT}, eps_frac={H.EPS_FRAC})")

    tbl = H.stage1_table(units, prior)
    tbl.to_csv(os.path.join(outdir, "sessions_stage1.csv"), index=False)

    ds = H.divide_summary(units)
    print("\n=== divide_summary (prior division) ===")
    for k, v in ds.items():
        print(f"  {k:20s} {v}")

    deg = _degeneracy(units, prior, DEGEN_SD)
    deg.to_csv(os.path.join(outdir, "sessions_degeneracy.csv"), index=False)
    n_deg = int(deg["degenerate"].sum())
    print(f"\n=== degeneracy: |m_tilde - mu0| > {DEGEN_SD} prior SDs in any dim "
          f"({n_deg}/{len(deg)} = {n_deg / len(deg):.1%}) ===")
    by_stage = (deg.groupby("stage")["degenerate"].agg(["sum", "count", "mean"])
                .rename(columns={"sum": "n_degenerate", "count": "n_sessions",
                                 "mean": "frac"}))
    by_group = (deg.groupby("group")["degenerate"].agg(["sum", "count", "mean"])
                .rename(columns={"sum": "n_degenerate", "count": "n_sessions",
                                 "mean": "frac"}))
    by_both = (deg.groupby(["group", "stage"])["degenerate"]
               .agg(["sum", "count", "mean"])
               .rename(columns={"sum": "n_degenerate", "count": "n_sessions",
                                "mean": "frac"}))
    print(by_stage.to_string(float_format=lambda v: f"{v:.3f}"))
    print(by_group.to_string(float_format=lambda v: f"{v:.3f}"))
    print(by_both.to_string(float_format=lambda v: f"{v:.3f}"))
    if n_deg:
        print("\n  which parameter is furthest out, among degenerate sessions:")
        print(deg.loc[deg["degenerate"], "max_dev_param"].value_counts().to_string())
        print("  trial counts of degenerate vs the rest (median): "
              f"{deg.loc[deg['degenerate'], 'n_trials'].median():.0f} vs "
              f"{deg.loc[~deg['degenerate'], 'n_trials'].median():.0f}")

    # PD rate by stage/group too — the same confounding worry applies to lam.
    pd_by = (pd.DataFrame(dict(group=[u.meta["group"] for u in units],
                               stage=[u.meta["stage"] for u in units],
                               pd_full=[u.pd_full for u in units],
                               lam=[u.lam for u in units]))
             .groupby(["group", "stage"])[["pd_full", "lam"]].mean())
    print("\n  mean pd_full / lam by group x stage:")
    print(pd_by.to_string(float_format=lambda v: f"{v:.3f}"))

    return dict(
        divide_summary=ds,
        degeneracy=dict(
            threshold_prior_sd=DEGEN_SD,
            n_degenerate=n_deg, n_units=int(len(deg)),
            frac=float(n_deg / len(deg)),
            by_stage=by_stage["n_degenerate"].astype(int).to_dict(),
            by_group=by_group["n_degenerate"].astype(int).to_dict(),
            frac_by_stage={k: float(v) for k, v in by_stage["frac"].items()},
            frac_by_group={k: float(v) for k, v in by_group["frac"].items()},
            by_param=(deg.loc[deg["degenerate"], "max_dev_param"]
                      .value_counts().to_dict() if n_deg else {}),
        ),
        pd_frac_by_group={k: float(v) for k, v in
                          pd.DataFrame(dict(
                              group=[u.meta["group"] for u in units],
                              pd_full=[u.pd_full for u in units],
                          )).groupby("group")["pd_full"].mean().items()},
    ), units


def reconcile(outdir: str, units: list[H.UnitStats], ref_outdir: str) -> dict:
    """Acceptance criterion 2.

    The pooled per-cell posterior should be (approximately) the prior times the product of
    that cell's per-session likelihoods:

        Lambda_pool = inv(Sigma0) + sum_i inv(S_tilde_i)
        m_pool      = inv(Lambda_pool) @ (inv(Sigma0) @ mu0 + sum_i inv(S_tilde_i) @ m_tilde_i)

    so `m_pool` predicted from the per-session fits must match the mean of the existing
    pooled posterior in `ref_outdir`. A systematic offset would mean the embedding or the
    session selection is wrong.

    Two further columns exist to separate the possible causes of any offset:

    * `n_trials` vs `n_trials_ref` — an exact check that the per-session run saw the SAME
      trials as the pooled run. If these match, session selection is not the problem.
    * `dfull_*` — the same prediction with `lam = 1` in every dimension, i.e. exact prior
      division with no `eps_frac` floor (`Lambda = sum_i inv(S_i) - (K-1) inv(Sigma0)`,
      skipped when that is not positive definite). Comparing `d_*` with `dfull_*` isolates
      how much of any discrepancy is the adaptive floor rather than the fits themselves.
    """
    prior = SPEC.prior()
    D = prior.n_dims
    mu0, sd0 = prior.loc_arr, prior.scale_arr
    P0 = prior.precision

    ref_csv = os.path.join(ref_outdir, "all_animals_all_stages.csv")
    if not os.path.exists(ref_csv):
        print(f"[warn] no reference run at {ref_csv}; skipping reconciliation")
        return dict(available=False, ref_outdir=ref_outdir)
    ref = pd.read_csv(ref_csv)

    by_cell: dict[tuple[str, str], list[H.UnitStats]] = {}
    for u in units:
        by_cell.setdefault((u.meta["animal"], u.meta["stage"]), []).append(u)

    rows, missing_ref = [], []
    for r in ref.itertuples():
        animal, stage = str(r.animal), str(r.stage)
        f = os.path.join(ref_outdir, "animals", animal, stage, "posterior_combined.npy")
        cell = by_cell.get((animal, stage))
        if cell is None or not os.path.exists(f):
            missing_ref.append(f"{animal}/{stage}")
            continue
        z_ref = to_unconstrained(np.load(f), prior.kinds)
        m_ref, S_ref, _ = gaussian_summary(z_ref, robust=H.ROBUST_DEFAULT)

        Lam = P0.copy()
        h = P0 @ mu0
        for u in cell:
            Si = np.linalg.inv(u.S_tilde)
            Lam = Lam + Si
            h = h + Si @ u.m_tilde
        S_pool = np.linalg.inv(Lam)
        m_pool = S_pool @ h

        # Exact (lam=1) division, no eps_frac floor: prior counted once across K sessions.
        Lam_f = -(len(cell) - 1) * P0
        h_f = -(len(cell) - 1) * (P0 @ mu0)
        for u in cell:
            Si = np.linalg.inv(u.S)
            Lam_f = Lam_f + Si
            h_f = h_f + Si @ u.m
        full_pd = bool(np.linalg.eigvalsh(0.5 * (Lam_f + Lam_f.T)).min() > 0)
        m_full = np.linalg.solve(Lam_f, h_f) if full_pd else np.full(D, np.nan)

        sd_ref = np.sqrt(np.diag(S_ref))
        sd_pool = np.sqrt(np.diag(S_pool))
        mc = sd_ref / np.sqrt(len(z_ref))       # MC error of the reference mean
        d = dict(animal=animal, group=str(r.group), stage=stage,
                 n_sessions=len(cell), n_sessions_ref=int(r.n_sessions),
                 n_trials=int(sum(u.meta["n_trials"] for u in cell)),
                 n_trials_ref=int(r.n_trials),
                 n_lam_below_1=int(sum(u.lam < 0.999 for u in cell)),
                 full_division_pd=full_pd)
        for j, name in enumerate(prior.param_names):
            d[f"d_{name}_priorsd"] = float((m_pool[j] - m_ref[j]) / sd0[j])
            d[f"d_{name}_refsd"] = float((m_pool[j] - m_ref[j]) / sd_ref[j])
            d[f"d_{name}_mc"] = float((m_pool[j] - m_ref[j]) / mc[j])
            d[f"dfull_{name}_priorsd"] = float((m_full[j] - m_ref[j]) / sd0[j])
            d[f"sdratio_{name}"] = float(sd_pool[j] / sd_ref[j])
            d[f"mref_{name}"] = float(m_ref[j])
            d[f"mpool_{name}"] = float(m_pool[j])
        rows.append(d)

    if not rows:
        print("[warn] reconciliation found no overlapping cells")
        return dict(available=False, ref_outdir=ref_outdir,
                    missing=missing_ref[:20], n_missing=len(missing_ref))

    rec_all = pd.DataFrame(rows)
    rec_all.to_csv(os.path.join(outdir, "reconciliation.csv"), index=False)

    print(f"\n=== Reconciliation vs {ref_outdir} ({len(rec_all)} cells; "
          f"{len(missing_ref)} reference cells absent from the per-session run) ===")
    n_trials_mismatch = int((rec_all["n_trials"] != rec_all["n_trials_ref"]).sum())
    n_sess_mismatch = int((rec_all["n_sessions"] != rec_all["n_sessions_ref"]).sum())
    # Cells where a session was omitted (leakage) are not a like-for-like comparison: the
    # prediction is missing one session's likelihood. Summarise on the matched cells and
    # say how many were set aside.
    rec = rec_all[rec_all["n_trials"] == rec_all["n_trials_ref"]].copy()
    if rec.empty:
        rec = rec_all
    print(f"  trial-count mismatch vs the pooled run: {n_trials_mismatch}/{len(rec_all)} "
          f"cells; session-count mismatch: {n_sess_mismatch}/{len(rec_all)}   "
          f"(0 = identical data went into both runs)")
    print(f"  summarising {len(rec)} trial-matched cells")
    print(f"  cells where exact lam=1 pooling is positive definite: "
          f"{int(rec['full_division_pd'].sum())}/{len(rec)}; cells with every session at "
          f"lam=1: {int((rec['n_lam_below_1'] == 0).sum())}")
    print(f"{'param':9s} {'med signed':>11s} {'med |d|':>9s} {'p90 |d|':>9s} "
          f"{'max |d|':>9s} {'corr':>7s} {'med |d|/refsd':>14s} {'med sd ratio':>13s} "
          f"{'med|d| lam=1':>13s} {'med|dfull|':>11s}")
    summary = {}
    clean = rec[rec["n_lam_below_1"] == 0]
    for name in prior.param_names:
        dv = rec[f"d_{name}_priorsd"].values
        dr = np.abs(rec[f"d_{name}_refsd"].values)
        dfull = np.abs(rec[f"dfull_{name}_priorsd"].values)
        corr = float(np.corrcoef(rec[f"mref_{name}"], rec[f"mpool_{name}"])[0, 1])
        d_clean = (float(np.median(np.abs(clean[f"d_{name}_priorsd"].values)))
                   if len(clean) else float("nan"))
        summary[name] = dict(
            median_signed_priorsd=float(np.median(dv)),
            median_abs_priorsd=float(np.median(np.abs(dv))),
            p90_abs_priorsd=float(np.quantile(np.abs(dv), 0.9)),
            max_abs_priorsd=float(np.abs(dv).max()),
            corr_mean=corr,
            median_abs_refsd=float(np.median(dr)),
            median_sd_ratio=float(np.median(rec[f"sdratio_{name}"])),
            median_abs_mc=float(np.median(np.abs(rec[f"d_{name}_mc"]))),
            median_abs_priorsd_all_lam1=d_clean,
            median_abs_priorsd_full_division=float(np.nanmedian(dfull)),
        )
        s = summary[name]
        print(f"{name:9s} {s['median_signed_priorsd']:>11.3f} "
              f"{s['median_abs_priorsd']:>9.3f} {s['p90_abs_priorsd']:>9.3f} "
              f"{s['max_abs_priorsd']:>9.3f} {corr:>7.3f} "
              f"{s['median_abs_refsd']:>14.2f} {s['median_sd_ratio']:>13.2f} "
              f"{d_clean:>13.3f} {s['median_abs_priorsd_full_division']:>11.3f}")
    print("  (d = predicted pooled mean - reference pooled mean, in prior SDs unless "
          "stated; 'lam=1' column restricts to the cells whose every session took full "
          "division; 'dfull' forces lam=1 with no eps_frac floor)")
    return dict(available=True, ref_outdir=ref_outdir,
                n_cells=int(len(rec_all)), n_cells_summarised=int(len(rec)),
                n_ref_cells_absent=len(missing_ref),
                ref_cells_absent=missing_ref[:20],
                n_trials_mismatch=n_trials_mismatch,
                n_sessions_mismatch=n_sess_mismatch,
                n_cells_all_lam1=int((rec["n_lam_below_1"] == 0).sum()),
                n_cells_full_division_pd=int(rec["full_division_pd"].sum()),
                per_param=summary,
                median_abs_priorsd_over_params=float(np.median(
                    [summary[n]["median_abs_priorsd"] for n in prior.param_names])))


def main() -> None:
    if SKIP_FIT:
        print(f"SKIP_FIT set — reusing posteriors in {OUTDIR}")
    else:
        run_fits()

    diag, units = diagnostics(OUTDIR)
    diag["reconciliation"] = reconcile(OUTDIR, units, REF_OUTDIR)

    mpath = os.path.join(OUTDIR, "manifest.json")
    manifest = {}
    if os.path.exists(mpath):
        with open(mpath) as f:
            manifest = json.load(f)
    manifest["stage1"] = dict(
        divide_mode="adaptive", robust=bool(H.ROBUST_DEFAULT),
        eps_frac=float(H.EPS_FRAC), **diag,
    )
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"\nAll done. Outputs in {OUTDIR}")


if __name__ == "__main__":
    main()
