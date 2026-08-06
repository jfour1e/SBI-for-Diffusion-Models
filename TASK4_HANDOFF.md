# Task 4 handoff — marmoset per-session stage 1

Self-contained brief. Paste this file's path into a fresh session, or hand it to an agent.
Read `HIERARCHICAL_PLAN.md` for the full design; this file is only what Task 4 needs.

**⚠ Do not run this in two places at once** — both would write `group_outputs_sessions/` and
corrupt each other. If a session and an agent are both on it, change `OUTDIR` in one.

## What you are building

One script: `scripts/fit_marmoset_sessions.py`. It produces **one NPE posterior per marmoset
session** (2130 sessions), which becomes the observation set for the three-level hierarchical
model in Task 5.

**This is amortized posterior evaluation only. Do NOT retrain NPE.** Use the existing
checkpoint so the results stay comparable to the per-cell runs already reported.

## Why per-session (don't "simplify" this away)

`scripts/fit_all_marmosets_all_stages.py` pools every session in an `(animal, stage)` cell
into a single observation. That makes session-to-session variability invisible and
inseparable from between-animal variability. The hierarchical model needs the session level
as its own level, so stage 1 must fit sessions **individually**. If you find yourself pooling,
you have rebuilt the existing script.

## Context: what already exists

Tasks 1–3 are done. The pieces you will use:

- `src/sbi_for_diffusion_models/hierarchical/` — `transforms.py`, `stage1.py`, `spec.py`,
  `model.py`, `io.py`, `contrasts.py`. **Import from the package root**, e.g.
  `import sbi_for_diffusion_models.hierarchical as H`.
- `H.MARMOSET_SPEC` — already declares the marmoset hierarchy (3 levels, groups
  `("WT", "Shank3")`, `unit_col="session_datetime"`, `covariates=("engaged",)`).
- `H.unit_stats(theta, prior, unit=..., meta=...)` — turns posterior samples into a stage-2
  observation. Defaults are already correct (`mode="adaptive"`, `robust=True`,
  `eps_frac=0.25`). **Do not override them without reading the Gotchas below.**
- Humans are complete: `hierarchical/human_robust/` and figures in `hierarchical/figures/`.
- Tests: `tests/test_hierarchical.py`, `tests/test_hierarchical_stage2.py` (49 tests).
  Full suite is 154 and passes. `pytest` is installed in `.venv`.

## The API you need

```python
from sbi_for_diffusion_models.load_marmoset import load_marmoset_sessions
from sbi_for_diffusion_models.mnpe import load_npe_decoupled

# Returns (sessions, meta). `sessions` is a list of 1x(T*trial_dim) float32 tensors;
# `meta` entries carry "session_datetime" and "n_trials".
# allowed_sessions is a whitelist of session_datetime keys — this is how you select
# ONE session at a time without touching the loader.
sessions, meta = load_marmoset_sessions(
    csv_path=DATA_PATH, animal=animal, stage=stage,
    log_rt=bool(cfg.LOG_RT_MANUALLY), seed=SEED,
    autoregressive=autoregressive, min_trials=MIN_TRIALS,
    allowed_sessions={one_session_datetime},
)

de, embedding_net, saved_cfg, _T = load_npe_decoupled(...)   # see the existing script
```

Per-session inference mirrors `fit_one_cell` in
`scripts/fit_all_marmosets_all_stages.py:297-340`, minus the pooling:

```python
x = session_tensor.reshape(1, -1).to(device, dtype=torch.float32)
with torch.no_grad():
    x_emb = embedding_net(x)
samples = posterior.sample((N_POST,), x=x_emb, show_progress_bars=False)
```

**Efficiency note:** load each `(animal, stage)` cell's sessions **once** with no whitelist,
then loop over the returned list embedding each session separately. Re-reading the CSV per
session (2130 times) is needlessly slow.

## Exact configuration — must match the existing run

| setting | value | why |
|---|---|---|
| `MODEL_NAME` | `lapse_noleak_ar` | same 7 params as the human model |
| checkpoint | `npe_lapse_noleak_ar_mixed_100_090_080_070_060.pt` | identical to `group_outputs_ar_120k_anylen` |
| `N_POST` | 5000 | `stage1.py` expects enough draws for a 7×7 covariance |
| `SEED` | 0 | reproducibility |
| PPC | **off** | not needed here and it dominates runtime |
| trial floor | **none** (`MIN_TRIALS=0`, `MIN_POOLED=0`) | see below |
| stages | all 6, including `60-40` | engagement is a covariate, not a filter |

**Include every session, no trial floor.** This is deliberate and differs from the per-cell
runs. A short session yields a wide `S̃` and is automatically down-weighted by the hierarchy;
deleting it discards real information. Trial counts are median 164, with 2060/2130 ≥10 trials,
1951 ≥20, 1673 ≥50. Record `n_trials` per session so a floor can be applied later as a
sensitivity analysis rather than baked in.

## Outputs

```
group_outputs_sessions/
  animals/<animal>/<stage>/<session_datetime>/posterior.npy    # (5000, 7)
  all_sessions.csv        # one row per session
  manifest.json
```

`all_sessions.csv` columns: `animal, group, stage, session_datetime, n_trials, accuracy,
engaged`, plus per-parameter posterior mean and SD. Engagement labels come from
`for_ryan_2026-07-26/for_ryan_2026-07-26/marmoset_session_engagement.csv` (2130 sessions,
1453 engaged, keyed by animal + stage + session).

`manifest.json`: model name, checkpoint, seed, `N_POST`, session counts per stage, and any
sessions skipped **with the reason**. Never skip silently.

Also add `load_marmoset_session_units()` to
`src/sbi_for_diffusion_models/hierarchical/io.py`, mirroring `load_human_units` — returns
`list[UnitStats]` with `meta` carrying `animal`, `group`, `stage`, `engaged`, `n_trials`.
Task 5 consumes that, not the CSV.

## Gotchas — measured, not hypothetical

These cost real time to rediscover. All are documented in `HIERARCHICAL_PLAN.md`.

1. **`p_lapse` is weakly identified in marmosets.** Its posterior is *wider than the prior*
   in ~21% of per-cell fits, and 84% of prior-division failures load on it. Expect worse
   per-session. This is structural, not a data-quantity problem — PD failure was measured to
   be **independent of trial count** (Spearman 0.019), which is exactly why per-session
   fitting is safe at all.
2. **Expect boundary/degenerate fits, and expect more than humans had.** In humans, 4/206
   subjects had `v` or `tau` pinned at a bound; two of them were in the 10-subject PMS group
   and were enough to inflate that group's apparent variability ~2×. Sessions have far fewer
   trials than pooled human sessions, so this will be more common. **Report the count.**
3. **Do not lower `eps_frac` below 0.25.** It is the floor on retained prior precision, applied
   in prior-standardised coordinates. It was 0.01 tied to the loosest dimension, which was
   inert on `v`/`w_*` and let estimates fly 63 prior SDs out. The current value bounds
   `S̃ ≤ 4 ×` prior variance. Lowering it reintroduces the bug.
4. **Keep `robust=True`** (trimmed covariance). Raw covariance inflates `a0` variance by up to
   4.3× from a handful of outlier draws, verified to be outliers around a single sharp mode,
   not bimodality.
5. **Marmoset `a0` posteriors are heavy-tailed** (median excess kurtosis 17.5) — real
   structure, not a transform artifact. Already handled by `robust=True`; don't re-litigate it.
6. `randomProb` has no single pulse reliability, so it is a factor level with no coherence
   value. Fine for Task 5's factor coding.

## Acceptance criteria

Task 4 is done when:

1. `all_sessions.csv` has a row for **every** one of the 2130 sessions, or a manifest entry
   explaining each omission.
2. **The reconciliation check passes:** pooling a cell's per-session `(m̃, S̃)` reproduces that
   cell's existing pooled posterior mean from `group_outputs_ar_120k_anylen` to within Monte
   Carlo error. This is the real test that the per-session fits are sane — do not skip it. A
   systematic offset means something is wrong with the embedding or the session selection.
3. `H.divide_summary(units)` is reported: fraction PD at λ=1, λ median/10th/min, count with
   λ<1. Compare against the human numbers (100% PD, λ=1.0 median) and the per-cell marmoset
   numbers (75.6% PD with robust covariance) — per-session should sit near or below the
   latter.
4. A degeneracy count: sessions whose `m̃` is >12 prior SDs from the prior mean in any
   dimension, broken down by stage and group. **If this is heavily skewed toward Shank3 or
   toward one stage, say so loudly** — it would confound the very group comparison the grant
   rests on.
5. `python -m pytest tests/ -q` still passes (154 tests), plus new tests for the loader.

## Commands

```bash
cd /projectnb/depaqlab/rsenne/sbi-python/SBI-for-Diffusion-Models

# GPU is free for this — the CPU is busy with stage-2 MCMC. NVIDIA L40S, torch CUDA works.
PYTHONUNBUFFERED=1 MODEL_NAME=lapse_noleak_ar N_POST=5000 SEED=0 \
  OUTDIR=group_outputs_sessions \
  .venv/bin/python scripts/fit_marmoset_sessions.py 2>&1 | tee logs/fit_sessions.log

.venv/bin/python -m pytest tests/ -q
```

Budget ~30–45 min on one GPU (the 287-cell run took ~75 min *with* PPC on two stages).
Always set `PYTHONUNBUFFERED=1` — without it stdout sits in the block buffer and progress is
invisible until the job ends.

## Explicitly out of scope

- The three-level model (Task 5). Do not write it; `model.py` has `two_level_model` only.
- Retraining NPE.
- Touching the human outputs or the existing per-cell runs.
- **One rename to do when Task 5 next edits `model.py`:** the between-unit scale site is
  called `tau`, colliding with the *parameter* named `tau` (non-decision time), so
  `variability_contrasts.csv` reads `param=tau, quantity=log_tau_ratio`. Rename the site to
  `sigma_between`. Not now — it would invalidate an in-flight SBC run.
