# Multilevel hierarchical model over NPE posteriors

**Status: 2026-09-17.** Both species are fitted.

| | state | current artefact |
|---|---|---|
| stage 1, human | ✅ | `group_outputs_humans_v2ann/` (n=111) |
| stage 1, marmoset | ✅ | `group_outputs_sessions_v2ann2/` (2129 sessions) |
| stage 2, human (two-level) | ✅ | `hierarchical/human_v2ann_student_t_fixed/` |
| stage 2, marmoset (three-level) | ✅ | `hierarchical/marmoset_v2ann2_student_t_fixed/` |
| sensitivity arms | ✅ | `*_normal_fixed`, `*_6d_fixed`, `*_student_t_v2prior` |
| stage-2 SBC | ⚠ **stale** | only `hierarchical/sbc_human_robust/`, a design that no longer exists |
| cross-species alignment | ▫ open | raw form now **invalid** — see below |
| full hierarchical SBC | ▫ open | never run |
| flow-surrogate validation | ▫ open | after the grant |

**Purpose:** grant. The deliverable is group-level posterior contrasts with honest
uncertainty, replacing per-subject-point-estimate t-tests.

## What this is, and what it is not

This is the **two-stage** approach: take the existing amortized NPE posteriors, divide out
the training prior to recover a per-unit likelihood, summarize it as a Gaussian, and use
those summaries as the data for a second-stage Bayesian population model.

It is **not** a joint hierarchical model, and it must not be described as one. A true
hierarchical model would put the hierarchy **inside the simulator** and train a single NPE
against it. That is a different design, it is the one to build if the question is "what does
a joint fit say", and two intermediate "stitched" designs were considered and rejected. Call
this what it is: two-stage, with an analytic prior division between the stages.

## Do not use — superseded claims

Read this section before lifting any number out of this file or out of an older run.

| claim | status | why |
|---|---|---|
| every human result at **n=206** (ASD 145 / TD 51 / PMS 10) | **INVALID** | wrong cohort; the correct one is n=111 (ASD 71 / TD 33 / PMS 7). |
| "fit all 206 subjects, do not apply the PMS QC filter (10 → 6)" | **INVALID** | superseded by the audit; `ALLspecies_trials_FINAL.csv.gz` is already QC-filtered via `passes_our_acc_trial_QC`. |
| ASD `v` ↓, ASD `w_corr` ↑, PMS `w_corr` ↑ | **LOST** | survived at n=206, not at n=111. Never made it back. |
| **raw** cross-species `z`-space alignment | **INVALID** | v2 priors are per-species, so the unconstrained scales differ. Verified: `raw_comparable(marmoset, human)` returns `False` for the nets the current fits used. Standardized `Δ/τ` only. |
| the v1 prior table (`a0` N(0,0.5), `v` N(0,0.5), `B` N(1,0.35), `tau` N(0,1.5), `p_lapse` N(−3,0.7)) | **STALE** | superseded by per-species `PRIOR_SPEC_V2`. The machinery survives only because `(μ₀, Σ₀)` is read from the prior builder at runtime. |
| any `p_lapse` group contrast, either species | **DO NOT REPORT** | `p_lapse` has negative common-test R² in humans — it carries no recoverable information. Its contrast is prior arithmetic. |
| the marginal marmoset `w_err` contrast as the headline | **MISLEADING ALONE** | it is a stage *average*; the real effect is group×stage and monotone in difficulty (below). |
| "SBC PASS" | **DOES NOT COVER ANY CURRENT FIT** | the only stage-2 SBC ran 2026-07-29, before the cohort fix and before v2. See [Validation status](#validation-status). |
| "PD failure is independent of trial count" | **WRONG, twice over** | it does depend on trial count below the range originally measured, and under v2 priors the problem largely dissolved anyway: marmoset full-PD is now **95.4%**, not 54.6%. |

## Current results

Both primary fits: Student-t population, `eps_frac = 0.25`, robust covariance, adaptive
division, `κ = 3`, LKJ(2) correlation shared across groups. Contrasts are in unconstrained
units; positive = group above reference. "Credible" below means the 95% CrI excludes zero.

### Marmoset — three-level (session → animal → group)

`hierarchical/marmoset_v2ann2_student_t_fixed/`, net `lapse_noleak_ar_v2`, 2129 sessions,
49 animals (WT 34 / 1414 sessions, Shank3 15 / 715). Diagnostics pass: max R̂ 1.01, min ESS
949, zero divergences, 825 s. Stage-1 division: **95.4% full-PD**, 98 units with `λ<1`,
`λ` median 1.0.

**Group means — exactly one credible contrast**, and it is the one the earlier
engagement-matched analysis also picked out:

| param | median | 95% CrI | reading |
|---|---|---|---|
| `w_err` | **+0.0414** | [+0.0086, +0.0742] | Shank3 shifts start more after an error |

`a0` (−0.261, p_dir 0.943) and `v` (−0.121, p_dir 0.936) are suggestive, not credible. Say
"suggestive"; do not say "credible".

**The `w_err` effect is group×stage and monotone in pulse difficulty** — this is the finding,
not the marginal:

| stage | 100-0 | 90-10 | 80-20 | 70-30 | 60-40 | randomProb |
|---|---|---|---|---|---|---|
| `w_err` contrast | −0.009 | +0.017 | +0.034 | **+0.058** | **+0.078** | **+0.070** |
| credible | no | no | no (p_dir 0.970) | **yes** | **yes** | **yes** |

The genotype effect is absent when the stimulus is unambiguous and grows as evidence gets
weaker. The marginal +0.041 averages that gradient away — reporting it alone both understates
the hard-stage effect and invents an easy-stage one. Also credible per-stage: 60-40 `a0`
−0.398, 60-40 `v` −0.186, randomProb `v` −0.220.

**Variability — 9 of 14 contrasts credible, all in the same direction (Shank3 more
variable).** The session-level ones have no analogue in the old per-cell analysis and are the
more novel claim: behavioral *instability* rather than a mean shift.

| level | credible contrasts (fold change, Shank3 / WT) |
|---|---|
| within-animal (session to session) | `v` 1.50×, `p_lapse` 1.35×, `a0` 1.33×, `B` 1.27×, `w_err` 1.26×, `w_corr` 1.17× — all p_dir ≥ 0.9996 |
| between-animal | `p_lapse` 1.72×, `w_err` 1.56×, `w_corr` 1.52× |

**Caveat that must ride with the marmoset variability numbers:** the fitted `ν` is
**2.39 [2.21, 2.57]** — extraordinarily heavy tails. 542 sessions have `u > 3` and 160 have
`u > 10`, max 216. The Student-t is doing heavy lifting; check
`unit_downweighting.csv` before quoting any variability contrast, and drop the `p_lapse` rows
entirely (see above).

**Engagement, modelled as a session covariate rather than a filter:** `v` +0.132 (credible),
`w_corr` −0.0072, `w_err` −0.0114 (both credible), `tau` −0.105 (p_dir 0.975, not credible).
Engaged sessions have higher drift and weaker history bias.

### Human — two-level (subject → group)

`hierarchical/human_v2ann_student_t_fixed/`, net `lapse_noleak_ar_human_v2`, n=111
(ASD 71 / TD 33 / PMS 7), reference TD. Diagnostics pass: max R̂ 1.00, min ESS 2064, zero
divergences, 180 s. Division 99.1% full-PD, one unit with `λ<1`. `ν` = 6.07 [3.61, 12.02].

**Group means — two credible contrasts, both PMS:**

| group | param | median | 95% CrI |
|---|---|---|---|
| PMS | `v` | **−0.566** | [−0.955, −0.182] |
| PMS | `B` | **−0.502** | [−0.846, −0.158] |

No ASD mean contrast is credible. The entire ASD story in the old version of this file was an
artifact of including 74 subjects who fail QC.

**Variability:** ASD `w_err` 1.81×, PMS `w_err` 1.94× (the latter barely — `lo95` = 0.0015).
Treat both as exploratory, for the reason in the next section.

### What survives across sensitivity arms

Arms: primary (EB prior) · `_student_t_v2prior` · `_6d_fixed` (drops `p_lapse`) ·
`_normal_fixed` (Normal population) · `human_final_student_t` (v1 prior, n=111).

**Mean contrasts are robust** — report them:

| | primary | v2prior | 6d | Normal | v1 prior |
|---|---|---|---|---|---|
| marmoset `w_err` | +0.041 | +0.042 | +0.043 | +0.041 | — |
| human PMS `v` | −0.566 | −0.562 | −0.562 | −0.692 | −0.580 |
| human PMS `B` | −0.502 | −0.500 | −0.509 | −0.423 | −0.541 |

All credible in every arm.

**Marmoset variability is robust** (within-session `a0` 1.26–1.35×, `v` 1.45–1.62×, credible
in every arm).

**Human variability is fragile, and this is a reporting constraint, not a footnote.** The set
of credible contrasts changes with every arm:

| arm | credible human variability contrasts |
|---|---|
| primary | ASD `w_err` 1.81×, PMS `w_err` 1.94× |
| v2prior | ASD `w_err` 1.81× |
| 6d (drop `p_lapse`) | ASD `w_err` 1.81× |
| Normal population | ASD `v` 1.38×, ASD `w_err` 1.91×, PMS `v` 1.80×, PMS `w_err` 1.92× |
| v1 prior | ASD `w_err` 1.63×, PMS `a0` 2.10×, PMS `tau` 2.39× |

Only ASD `w_err` appears in all five. Do not report a human variance contrast without this
table alongside it.

## Method — the part that held up

**Core idea.** NPE gives `q_i(θ) ≈ p(θ|x_i) ∝ p(x_i|θ) π(θ)`, so the per-unit likelihood is
`ℓ_i(z) ∝ q_i(z)/π(z)` in unconstrained space `z = T⁻¹(θ)`. Dividing `π` out is essential: it
appears once per session, so with ~43 sessions per marmoset, not dividing would count the
prior 43 times, crush estimates toward the prior mean, and shrink `σ_within`.

**Every prior is Gaussian in unconstrained space**, per dimension (`sigmoid` / `exp` /
`identity` links — `PARAM_KINDS` in `priors.py`), so `π(z) = N(μ₀, Σ₀)` with `Σ₀` diagonal.
`(μ₀, Σ₀)` and the transforms are read **from the prior builder named by the stage-1 run's
manifest**, never hardcoded — this is what makes v2 priors and mouse priors work without code
changes, and it is what correctly kills raw cross-species alignment under v2.

**The ratio is Gaussian in canonical form.** With `q_i ≈ N(m_i, S_i)`:
`Λ_i = S_i⁻¹ − Σ₀⁻¹`, `h_i = S_i⁻¹m_i − Σ₀⁻¹μ₀`, and when `Λ_i` is PD,
`ℓ_i ∝ N(m̃_i, S̃_i)` with `S̃_i = Λ_i⁻¹`, `m̃_i = S̃_i h_i`. Stage 2 then marginalizes
analytically: the observation is `MVN(μ, S̃_i + u_i Σ)`, which is why it costs minutes, not
hours.

**Three implementation decisions that were each forced by a measured failure** — keep them:

1. **Division in prior-standardised coordinates, `eps_frac = 0.25`.** In raw coordinates a
   single scalar floor was tied to the loosest dimension and never bound on tight ones, which
   let near-flat likelihoods produce point estimates up to 63 prior SDs out. Standardising
   makes `eps_frac` mean the same thing in every dimension and gives a hard guarantee: no
   direction's measurement variance exceeds `1/eps_frac ×` the prior variance. It also makes
   the admissible `λ` closed-form.
2. **A per-unit prior-division fraction `λ_i`**, not eigenvalue flooring. Flooring was tested
   and rejected: it moved the marmoset PD rate 71.1% → 71.1%, because the bad eigenvalues are
   substantially negative (min −3.4), not marginally so.
3. **Student-t population distribution** (scale mixture `u_j ~ InvGamma(ν/2, ν/2)`,
   `z_j|u_j ~ MVN(μ, u_jΣ)`). A Normal population let a handful of degenerate NPE fits
   fabricate variability findings. The mixture form is what **preserves the analytic
   marginalisation**, and `u_j` doubles as an outlier diagnostic
   (`unit_downweighting.csv`). `ν` is shared across groups — 7 PMS subjects cannot identify a
   group-specific `ν`.

**Robust covariance is the default** (`ROBUST_DEFAULT = True` in `stage1.py`, pinned by a
test). Outlier draws don't move the posterior mean but badly inflate the variance, worst in
`a0` (median 1.13×, max 4.26×, a third of marmoset units inflated >1.25×), which would make
those units look less informative than they are and under-weight them in the hierarchy.

**`a0` is heavy-tailed but not bimodal** — settled in `scripts/hierarchical_a0_check.py`.
A 2-component mixture beats 1 on BIC for the 10 highest-kurtosis marmoset units, but mode
separation is 0.71 SD and the mixture density at the plain Gaussian mean is 1.000× its own
peak: the mean sits on the mode. The second component is fitting outliers, not a rival mode.
So the `a0` contrast is usable, and the Gaussian summary is not centring on a disfavoured
value.

## Validation status

**The one stage-2 SBC that exists does not cover any current fit.**
`hierarchical/sbc_human_robust/` (2026-07-29): human, two-level, Student-t, 96 + 32
replicates, **2/42 chi-square rejections against 2.1 expected, 0/42 KS, power check 26/42 →
PASS**. That is a genuine pass, and the power check makes it meaningful rather than
vacuous. But it predates the cohort fix (2026-07-31) and the v2 priors (2026-08-19), and
there has never been a marmoset SBC at all. **Re-running SBC on the two current fits is the
highest-value open item**, and the three-level model is the one with no calibration evidence
whatsoever.

Scope limit worth remembering: stage-2 SBC validates the sampler and the identifiability
constraints *under the model's own assumptions*. It does **not** test whether the population
distribution fits real data — that failure was caught by looking at per-subject estimates,
not by SBC.

Standard NUTS gates on every reported fit: R̂ < 1.01, ESS > 400 per population parameter,
zero divergences. Both current fits pass.

## Open work

1. **Re-run stage-2 SBC** on `marmoset_v2ann2_student_t_fixed` and
   `human_v2ann_student_t_fixed` (`scripts/hierarchical_validate.py`). Without this, no
   current fit has calibration evidence.
2. **Cross-species alignment — standardized only.** Compute the posterior over cosine
   similarity between `Δ_marmoset` and `Δ_human(PMS−TD)` using `Δ_d/τ_d`, plus per-dimension
   sign agreement. The raw form must stay refused by `require_raw_comparable`. Caveat for the
   figure caption, not just the text: the human task uses independent-Bernoulli pulses with a
   coin-flip cascade and T=200, the marmoset task uses exclusive XOR pulses — identical
   parameter *names* do not guarantee identical parameter *meaning*, and `v` in particular
   depends on pulse statistics.
3. **Grant tables and figures** from `scripts/hierarchical_report.py` and
   `scripts/marmoset_grant_figure.py`. The marmoset panel must show the per-stage gradient,
   not the marginal.
4. **Full hierarchical SBC** (`μ_group → μ_animal → z_session →` real simulator → stage 1 NPE
   → stage 2). The only check that validates the whole chain including the NPE step. Reduced
   design (~12 animals × 6 stages) to keep it overnight-sized. Required before anything is
   written up as final.
5. **Flow-surrogate validation** (after the grant). Replace the Gaussian `q_i` with a flow or
   KDE on a stratified subset, redo stage 2 by MCMC over per-session latents, confirm the
   contrasts don't move. **Stratify by `a0` kurtosis** — a uniform subset would mostly contain
   cells where the Gaussian is already fine and would prove nothing.

## Caveats that must ride with any reported number

- **No `p_lapse` contrast**, either species. It has negative common-test R² in humans; its
  marmoset posterior/prior variance ratio exceeds 1.0 in a fifth of cells. The `_6d_fixed`
  arms exist to show the other conclusions don't depend on it — they don't.
- **No raw cross-species comparison** under v2. Standardized `Δ/τ` only.
- **Human variance contrasts only with the arm table** in the section above.
- **Marmoset `w_err` only as a group×stage gradient**, not as the marginal.
- **`w_corr`/`w_err` are additively parameterized on a bounded scale.** The simulator applies
  `a0_eff = clamp(a0 + w·prev_choice, 0, 1)`, an identity link with a hard clamp, not a
  link-based regression. Measured: the clamp binds for 0/287 marmoset cells and 2/111 human
  subjects, so the fitted results are unaffected, but `w` is **not scale-free** — the same `w`
  means a different behavioral shift depending on where `a0` sits, and marmoset `a0` spans
  0.23–0.81. This matters because `w_err` is the headline marmoset finding. It also means
  stage 2 puts its population distribution on `logit(a0)` but on raw `w`, so the two are not
  on a common scale. Revisit at the next retrain, not before — it would need a new
  `MODEL_NAME` and a full re-simulation.
- **NPE misspecification propagates.** The hierarchy quantifies uncertainty; it does not fix
  bias. One known instance: the simulator places ~58% of RT mass exactly on the 0.25 s pulse
  lattice against a ~7 percentage-point excess in real data. The PPC panels remain the check
  on this, and this model does not replace them.
- **Do not use the synthetic-likelihood / ELPD cross-validation metric** for model comparison
  here. It was examined and rejected as uninterpretable; `crossval_elpd` in
  `model_comparison.py` is still present but should not be reported.
- **Small groups.** Shank3 n=15 animals, PMS n=7 subjects. Group-specific `σ` is estimable but
  weakly, and hyperpriors on the log scales are doing real work — which is exactly why the
  prior-sensitivity arms exist.
- **`randomProb` has no fixed pulse reliability**, so it is a factor level with no coherence
  value. Fine for factor coding, a problem for the coherence variant.

## File layout

```
src/sbi_for_diffusion_models/hierarchical/
  spec.py         HierarchySpec per species; raw_comparable / require_raw_comparable;
                  stage1_model_names allow-list (a new net must be added on purpose)
  transforms.py   z <-> theta bijectors; (mu0, Sigma0) FROM the prior builder
  stage1.py       posterior samples -> (m_i, S_i) -> (m~_i, S~_i); lambda_i; robust cov
  model.py        two_level_model, three_level_model; Normal or Student-t population
  io.py           saved NPE posteriors -> UnitStats -> stage-2 arrays, per species
  contrasts.py    group / per-stage / variability contrasts, natural units, shrinkage,
                  cross-species alignment

scripts/
  hierarchical_probe.py       feasibility + PD + Gaussianity diagnostics
  hierarchical_a0_check.py    a0 bimodality check
  hierarchical_fit.py         stage 2 driver (both levels)
  hierarchical_fit_v2prior.py prior-sensitivity arm
  hierarchical_validate.py    stage-2 SBC with power check
  hierarchical_report.py      tables + figures
  fit_marmoset_sessions.py    marmoset per-session stage 1
  marmoset_grant_figure.py, prior_robustness_figures.py, stage2_signal_check.py
  submit_hierarchical_stage2.sh, submit_hier_gpu.sh

tests/test_hierarchical.py, tests/test_hierarchical_stage2.py
```

Naming note: one model parameter is called `tau` (non-decision time) and the between-unit
scale was also conventionally `τ`. The model sites are now **`sigma_between`** and
**`sigma_within`**, with a `level` column in `variability_contrasts.csv`. Pre-2026-08 outputs
(including `sbc_human_robust/`) still use the old `tau` site name.

Every output directory carries a `manifest.json` with net name, source dir, cohort counts,
transitive stage-1 provenance, division settings, hyperparameters, and NUTS diagnostics.
`EXPECT_GROUPS` hard-fails a run whose cohort counts are wrong — this is the guard that the
2026-07-31 audit added, and it is the reason a wrong-cohort fit cannot recur silently.
