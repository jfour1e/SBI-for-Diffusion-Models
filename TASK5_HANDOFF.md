# Task 5 handoff — marmoset stage 2 (three-level model)

Self-contained brief. Read `HIERARCHICAL_PLAN.md` for the full design; this file is what
Task 5 needs. Tasks 1–4 are done; stage-1 marmoset data is on disk and ready.

## What you are building

The three-level hierarchical model for marmosets — **session → animal → group** — fit to the
2123 per-session stage-1 summaries in `group_outputs_sessions/`, plus its contrasts and its
SBC. This is the analysis the grant's marmoset claims rest on.

## The model (these choices are settled — do not redesign them)

The PI chose these explicitly. Stage is a fixed effect in ONE joint model (not per-stage
fits), and engagement is a session-level COVARIATE (not a filter).

Indices: session `i`, animal `a(i)`, group `g(a)`, stage `s(i)`, engagement `e_i ∈ {0,1}`.

```
m̃_i        ~ MVN( μ_animal[a(i)] + β_stage[s(i)] + β_gxs[g(a),s(i)] + β_eng·e_i ,
                   S̃_i + u_i · Σ_within[g(a)] )
μ_animal[a] ~ MVN( μ_group[g(a)] , Σ_between[g(a)] )
Σ_within[g]  = diag(σ_within[g]) · Ω_w · diag(σ_within[g])
Σ_between[g] = diag(σ_between[g]) · Ω_b · diag(σ_between[g])
u_i         ~ InvGamma(ν/2, ν/2)          # Student-t session level; ν shared, Gamma(2,0.1)
μ_group[g]  ~ N( μ₀ , κ·σ₀ )              # κ = 3
log σ_*[g]  ~ N( log(0.5·σ₀) , 0.5 )
Ω_w, Ω_b    ~ LKJ(2)                      # each SHARED across groups
```

Non-negotiable details:

- **`σ_within` and `σ_between` are indexed by group.** This is what makes the
  "is Shank3 more variable" claim estimable. It is not optional.
- **`Ω` is shared across groups.** 15 Shank3 animals cannot identify a separate 7×7
  correlation matrix.
- **Identifiability:** treatment-code the interaction — `β_gxs[WT, s] ≡ 0` for all `s`, and
  constrain `Σ_s β_gxs[Shank3, s] = 0`. Sum-to-zero `β_stage` over the 6 stages. The group
  main effect lives in `μ_group`. Without both constraints the main effect and the
  interaction are confounded and the sampler will tell you so.
- **Non-centred parameterisation for `μ_animal`** (and `β_gxs`), or NUTS will fight the
  funnel when `σ_between` is small. 49 animals × 7 = 343 latents; that is fine.
- **Session latents marginalise out analytically** — that is the whole design. The
  observation covariance is `S̃_i + u_i·Σ_within`. Do NOT introduce a per-session `z_i`.
- **All 6 stages, including 60-40.** Engagement is a covariate, so nothing is filtered on a
  bar that is miscalibrated at 60-40.
- Student-t at the **session** level (Task 4 found 9 degenerate sessions; Task 3 found a
  Normal population fabricates variability findings). Animal level may start Normal; expose
  `pop_dist` so a t animal level can be tried.

## Rename to do first (small, and now is the right moment)

The between-unit scale site is currently called `tau`, which collides with the *parameter*
named `tau` (non-decision time) — `variability_contrasts.csv` reads
`param=tau, quantity=log_tau_ratio`. **Rename the sites to `sigma_between` / `sigma_within`
in both `two_level_model` and the new three-level model**, so the two are consistent.

This touches human outputs, which is intended here (the Task 4 agent was told not to; you
are). After renaming, re-run the human fit and figures — cheap:

```bash
EPS_FRAC=0.25 POP_DIST=student_t OUTDIR=hierarchical/human_robust \
  .venv/bin/python scripts/hierarchical_fit.py
EPS_FRAC=0.25 POP_DIST=normal    OUTDIR=hierarchical/human_normal \
  .venv/bin/python scripts/hierarchical_fit.py
.venv/bin/python scripts/hierarchical_report.py
```

The human **SBC does not need re-running** — only site names change, the model is
mathematically identical. Say so in the plan rather than silently leaving it.

## What already exists

- `H.load_marmoset_session_units(...)` in `hierarchical/io.py` → `list[UnitStats]` with
  `meta` carrying `animal`, `group`, `stage`, `engaged`, `n_trials`, `accuracy`.
  Has `min_trials=` for the sensitivity arms.
- `H.units_to_arrays(units, spec)` → `(m_obs, S_obs, group_idx, labels)`. You will need
  additional index vectors (animal, stage) — build them from `meta`.
- `H.MARMOSET_SPEC` — 3 levels, groups `("WT", "Shank3")`, reference `WT`,
  `stage_levels` all 6, `covariates=("engaged",)`.
- `scripts/hierarchical_fit.py` — currently raises `NotImplementedError` for species with a
  subject level. Extend it; keep the human path working.
- `scripts/hierarchical_validate.py` — stage-2 SBC with a power check. Extend to three-level.
- `hierarchical/contrasts.py` — `group_mean_contrasts`, `variability_contrasts`,
  `group_means_natural`, `shrinkage_estimates`, `alignment`. Reuse; add per-stage contrasts.
- `scripts/hierarchical_report.py` — figure generator, driven by the tidy contrast CSVs, so
  it should mostly work for marmosets once the CSVs exist.
- 161 tests pass. `pytest` is in `.venv`.

## Deliverables

Into `hierarchical/marmoset/`:

1. Group mean contrasts `Δ = μ_group[Shank3] − μ_group[WT]` per parameter, and **per-stage**
   contrasts `Δ + β_gxs[Shank3,s]`.
2. Variability contrasts at **both** levels: `log σ_between[Shank3] − log σ_between[WT]`
   (between-animal) and `log σ_within[Shank3] − log σ_within[WT]` (session-to-session). The
   session-level one has no analogue in the existing analysis and may be the more novel claim.
3. `β_eng` — the engagement effect, per parameter.
4. Shrinkage-corrected per-animal estimates.
5. `contrast_draws.npz` so Task 6 (cross-species alignment vs the human PMS contrast) can
   consume the draws without refitting. Marmoset and human share a prior, so raw alignment is
   valid — `H.require_raw_comparable` will confirm.
6. Manifest with hyperparameters, diagnostics, and the stage-1 division summary.

## The cross-check that decides whether this is right

**`w_err` must come out Shank3 > WT at 80-20, 70-30, and randomProb.** The existing
frequentist analysis finds exactly that (Cohen's d = 1.10, 1.24, 1.39; engaged-only refit
`group_outputs_engaged/engaged_vs_all_report.md`), and `w_err` is the only parameter with a
genotype effect there. The hierarchical model should reproduce the direction with
better-calibrated uncertainty.

**If the sign flips, stop and investigate — do not report it as a new finding.** A flip most
likely means an indexing bug (animal/stage/group vectors misaligned) or the interaction
constraint being wrong. Verify indexing by checking that a few known cells' `m̃` values land
under the right animal and stage.

Expect the hierarchical intervals to be **tighter** than the old per-cell ones. That is
correct, not a bug — Task 4 showed the pooled per-cell posteriors were ~√6 too wide because
the embedding saturates. Do not "fix" it.

## Gotchas — measured, not hypothetical

1. **`p_lapse` is weakly identified in marmosets** (posterior wider than the prior in ~21% of
   cells; 84% of prior-division failures load on it). Do not present a marmoset `p_lapse`
   contrast without saying the prior is doing much of the work. Run a **6-dimensional
   sensitivity fit dropping `p_lapse`** — if the other six contrasts are unchanged, that is a
   strong robustness statement.
2. **Prior division is much weaker per-session than per-cell:** 54.6% of sessions admit full
   division (`λ=1`), 961/2123 have `λ<1`, 45 at exactly `λ=0`. Report `H.divide_summary`.
   PD tracks engagement (engaged 61.4% vs disengaged 40.0%) — **this matters for interpreting
   `β_eng`**, because disengaged sessions are systematically less informative, not just
   different. Say so explicitly when reporting `β_eng`.
3. **A Normal population fabricates variability findings.** In humans it produced a spurious
   5–10× PMS heterogeneity claim; the real value under Student-t is 2–3×. Always report the
   `u_i` down-weighting diagnostic alongside any variability contrast.
4. **Do not lower `eps_frac` below 0.25 or disable `robust`.** Both guard measured bugs; the
   plan explains each.
5. Degeneracy is *not* confounded with genotype (9/2123, WT 6 / Shank3 3, Fisher p = 1.0), so
   you should not need to exclude anything. If your fit disagrees, investigate before excluding.
6. 7 sessions were omitted in Task 4 (all ≤12 trials, none engaged); they lean Shank3
   (5 of 7). Immaterial at this scale but mention it in the manifest.

## Acceptance criteria

1. NUTS diagnostics clean: R-hat ≤ 1.01, ESS ≥ 400 on every population parameter, **zero
   divergences**. Divergences here usually mean the non-centred parameterisation was not
   applied — fix the parameterisation, do not just raise `target_accept`.
2. **Stage-2 SBC for the three-level model passes, with a power check.** Same standard as
   Task 3: main rejections near the chance floor (~2.1/42-ish, scaled to however many scalars
   you track), power check rejecting many. A pass without a power check is not a pass.
3. The `w_err` cross-check above.
4. `H.divide_summary` and the `u_i` down-weighting both reported.
5. `.venv/bin/python -m pytest tests/ -q` passes — 161 currently — plus new tests for the
   three-level model. Include a test that the identifiability constraints hold (e.g.
   `β_gxs[WT,·] == 0` and `Σ_s β_gxs[Shank3,s] ≈ 0`) and one checking the model's marginal
   covariance is `S̃_i + u_i·Σ_within`, mirroring the existing two-level density test.
6. A "Task 5 results" section in `HIERARCHICAL_PLAN.md`, in the style of Tasks 1–4:
   what was measured, what surprised you, what you could NOT conclude.

## Practical

```bash
cd /projectnb/depaqlab/rsenne/sbi-python/SBI-for-Diffusion-Models
PYTHONUNBUFFERED=1 SPECIES=marmoset OUTDIR=hierarchical/marmoset \
  .venv/bin/python scripts/hierarchical_fit.py 2>&1 | tee logs/fit_marmoset_stage2.log
```

- **CPU-bound** (NumPyro/JAX is CPU-only here; only 1 core). The human two-level fit took
  73 s for 4×(1000+1000); this model is bigger — budget considerably longer and run fits in
  the background. SBC is the long pole: budget hours, and start it early.
- Always `PYTHONUNBUFFERED=1`, or progress is invisible until the job ends.
- The GPU is free but useless here — JAX has no CUDA build in this venv.

## Out of scope

- Task 6 (cross-species alignment + final report figures) — but DO write
  `contrast_draws.npz` so Task 6 is trivial.
- Re-running marmoset stage 1, retraining NPE, touching `group_outputs_ar_120k_anylen` or
  `group_outputs_engaged`.
