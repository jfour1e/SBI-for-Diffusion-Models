# Multilevel hierarchical model over NPE posteriors — plan

**Status:** design agreed 2026-07-29. Tasks 1–4 **done**; findings folded into the sections
below. Tasks 5–8 outstanding.

| task | state | headline |
|---|---|---|
| 1 feasibility probe | ✅ | prior division viable; needs the `λ_i` mechanism for marmosets |
| 2 scaffolding + tests | ✅ | `a0` heavy-tailed but not bimodal; robust covariance now default |
| 3 human stage 2 | ✅ | **SBC PASS**; 5 contrasts stable across every variant; figures ready |
| 4 marmoset per-session stage 1 | ✅ | 2123/2130 sessions; pooling shown not to sharpen posteriors |
| 5 marmoset stage 2 (three-level) | ▫ | **next** |
| 6 cross-species alignment + report | ▫ | |
| 7 full hierarchical SBC | ▫ | |
| 8 flow-surrogate validation | ▫ | after the grant |

Two corrections were made to earlier sections after later measurement contradicted them —
both are marked inline with ⚠. Trust the corrections, not the original text.
**Scope:** marmosets and humans only. Mice are a later problem, but every interface
here is built so mice drop in without a rewrite (see [Extending to mice](#extending-to-mice)).
**Purpose:** grant. The deliverable is group-level posterior contrasts with honest
uncertainty, replacing the current per-subject-point-estimate t-tests.

## Contents

- [What we are replacing and why](#what-we-are-replacing-and-why)
- [The core idea](#the-core-idea)
- [Task 1 results (measured 2026-07-29)](#task-1-results-measured-2026-07-29)
- [Task 2 results (measured 2026-07-29)](#task-2-results-measured-2026-07-29)
- [Task 3 results (measured 2026-07-29)](#task-3-results-measured-2026-07-29)
- [Task 4 results (measured 2026-07-29)](#task-4-results-measured-2026-07-29)
- [⚠ Data provenance audit — the Task 3 human results were on the WRONG COHORT](#-data-provenance-audit--the-task-3-human-results-were-on-the-wrong-cohort)
- [Why this is cheap: analytic marginalization](#why-this-is-cheap-analytic-marginalization)
- [Stage 1 — per-unit NPE posteriors](#stage-1--per-unit-npe-posteriors)
- [Stage 2 — the hierarchical models](#stage-2--the-hierarchical-models)
- [Deliverables](#deliverables)
- [Validation](#validation)
- [Known risks](#known-risks)
- [Extending to mice](#extending-to-mice)
- [File layout](#file-layout)
- [Task breakdown](#task-breakdown)

## What we are replacing and why

Current group analysis (`scripts/fit_all_marmosets_all_stages.py`,
`scripts/fit_all_humans.py`) collapses each subject to a **posterior mean**, then runs
Welch t-tests and a cluster-robust ANOVA on those means. Three problems for a grant:

1. **It throws away the posterior width.** A marmoset fit from 60 pooled trials and one
   from 4000 count equally. The human PMS group (n=10, one of them 35 trials) is where
   this hurts most.
2. **Marmoset sessions are pooled before fitting**, so session-to-session variability is
   invisible — it cannot be separated from between-animal variability, and it cannot be
   reported as a finding.
3. **No shrinkage.** Noisy per-subject estimates dominate the scatter and inflate the
   apparent within-group spread.

A hierarchical model fixes all three and yields the four things the grant needs:
within-species group contrasts, between-group differences in **variability**,
cross-species alignment, and shrinkage-corrected per-subject estimates.

## The core idea

We do **not** retrain NPE hierarchically. We use the existing amortized posteriors as
the data for a second-stage Bayesian model. Two facts make this clean:

**Fact 1 — every prior is Gaussian in unconstrained space.** From
`src/sbi_for_diffusion_models/priors.py`, `build_prior_theta_lapse_noleak_ar` (used by
BOTH `lapse_noleak_ar` for marmosets and `lapse_noleak_ar_human` for humans):

| dim | parameter | transform | unconstrained prior |
|---|---|---|---|
| 0 | `a0` | sigmoid | N(0.0, 0.5) |
| 1 | `v` | exp | N(0.0, 0.5) |
| 2 | `B` | exp | N(1.0, 0.35) |
| 3 | `tau` | sigmoid | N(0.0, 1.5) |
| 4 | `p_lapse` | sigmoid | N(−3.0, 0.7) |
| 5 | `w_corr` | identity | N(0.0, 0.25) |
| 6 | `w_err` | identity | N(0.0, 0.25) |

So with `z = T⁻¹(θ)` (logit / log / identity per dimension), the NPE training prior is
**exactly** `π(z) = N(z; μ₀, Σ₀)` with `Σ₀` diagonal and `μ₀`, `Σ₀` known constants.
The hierarchy lives entirely in `z`-space: unbounded, roughly symmetric, and the prior
is analytic rather than something we have to evaluate numerically.

These values must be **read from the model spec at runtime, never hardcoded** — mouse
priors differ (see [Extending to mice](#extending-to-mice)).

**Fact 2 — an NPE posterior implies a likelihood.** NPE gives
`q_i(θ) ≈ p(θ | x_i) ∝ p(x_i | θ) π(θ)`, so the per-unit likelihood is

```
ℓ_i(z) ∝ q_i(z) / π(z)
```

Dividing out `π` is essential: it appears once per session, so with ~43 sessions per
marmoset, *not* dividing it out would count the prior 43 times and crush the estimates
toward the prior mean while shrinking `σ_within`.

We approximate `q_i` in `z`-space by a Gaussian `N(m_i, S_i)` (mean and full covariance
of the 5000 transformed posterior samples we already save). Then the ratio is Gaussian
in canonical form:

```
Λ_i = S_i⁻¹ − Σ₀⁻¹          (precision)
h_i = S_i⁻¹ m_i − Σ₀⁻¹ μ₀    (potential)
```

and, **when `Λ_i` is positive definite**, `ℓ_i(z) ∝ N(z; m̃_i, S̃_i)` with

```
S̃_i = Λ_i⁻¹        m̃_i = S̃_i h_i
```

`(m̃_i, S̃_i)` is the prior-free estimate of that session's parameters and its
uncertainty. PD-ness is a real constraint, not a formality: it holds for 99% of human
subjects but only 71% of marmoset cells, which is what the `λ_i` mechanism below exists
to handle.

## Task 1 results (measured 2026-07-29)

Run `python scripts/hierarchical_probe.py`; outputs in `hierarchical/probe/`. Measured on
the 287 existing marmoset per-cell posteriors, the 250 engaged-only ones, and all 206
human per-subject posteriors — no new fitting.

**Finding 1 — prior division works for humans, needs a fix for marmosets.**

| source | units | `Λ_i` positive definite |
|---|---|---|
| human subjects | 206 | **99.0%** (2 failures) |
| marmoset cells | 287 | **71.1%** |
| marmoset engaged cells | 250 | 74.0% |

**Finding 2 — the failure is almost entirely `p_lapse`.** Across the 83 non-PD marmoset
cells, the offending eigendirection loads 0.84 (mean squared loading) on `p_lapse` and
0.11 on `v`; every other dimension is ≤0.04. Marmoset `p_lapse` posteriors have a
posterior/prior variance ratio of 0.64 at the median and **exceed 1.0 in 20.8% of cells**
— the data do not improve on the prior at all there. In humans the same ratio never
exceeds 0.83. `p_lapse` is weakly identified in the marmoset task, full stop.

**Finding 3 — and this is the good news — the failure is independent of trial count.**
Spearman correlation of the `p_lapse` variance ratio with pooled trials is 0.019, and of
the minimum eigenvalue with pooled trials 0.084. PD rate by pooled-trial quartile is
64%, 68%, 78%, 75% — no trend, across a 5× range in trials (median 478 to 2412).

This matters enormously for the plan: it means **the per-session stage 1 will not be worse
than this probe**, even though sessions have far fewer trials (median 164) than pooled
cells. The problem is structural non-identifiability of the lapse rate in this task, not
a data-quantity problem. Had it been trial-driven, per-session fitting would have been
much worse than the probe suggests and the whole approach would have needed rethinking.

> **⚠ CORRECTED by Task 4 — the prediction in the paragraph above was wrong.** Per-session
> PD rate came out at **54.6%**, not "no worse than 75.6%". Measured per session, PD *does*
> depend on trial count: 40.7% → 51.8% → 55.6% → 61.2% → 64.0% across trial-count quintiles
> (Spearman +0.169, p = 5e-15).
>
> The error was extrapolation. Finding 3's null trend was measured across pooled cells
> spanning 478–2412 trials; per-session counts (median 164, minimum 1) sit **below that
> entire range**, and the trend reappears there. A flat relationship inside a window says
> nothing about outside it.
>
> What survives: `p_lapse`'s structural non-identifiability is real and is still the dominant
> cause, and the approach remains viable because the `λ_i` mechanism absorbs the degradation
> (λ median still 1.0). What does not survive: the claim that trial count is irrelevant.
> Expect the mouse data — shorter sessions again — to be worse still, and do not repeat this
> extrapolation there.

**Finding 4 — the Gaussian approximation's weak point is `a0`, not `p_lapse`.** This
reverses the guess made before measuring. In marmoset unconstrained space, `a0` has
median |skew| 1.03 and median **excess kurtosis 17.5, 90th percentile 197** — severe.
All other dimensions sit at median excess kurtosis ≤1.5. This is **not** a transform
artifact: zero samples fall anywhere near the logit boundary (`|z| > 10` never occurs for
`a0`, and the smallest natural-space `a0` seen is 0.137), and robust trimming inflates
variance by only 1.13× at the median. The heavy tails are real posterior structure, most
likely bimodality in starting-point bias for some cells. Human `a0` is by contrast
almost perfectly Gaussian (median |skew| 0.05, median excess kurtosis 0.12).

### Decisions forced by these results

1. **Stage 1 uses a per-unit prior-division fraction `λ_i`** (see
   [Stage 1](#the-prior-division-fraction)). Plain eigenvalue flooring was tested and
   rejected: it lifts the marmoset PD rate from 71.1% to only 71.1% at a 1%-of-prior-
   precision floor, because the bad eigenvalues are substantially negative (minimum
   −3.4), not marginally so.
2. **Robust trimming is not the fix.** Tested: it moves the marmoset PD rate 71.1% →
   75.6% while trimming a median 0.26% of samples. Keep it as an option for the
   covariance estimate (it is worth having for `a0`) but it does not solve PD.
3. **`a0` is the priority for the flow-surrogate validation** (validation step 4), and
   the `a0` group contrast should be treated as the least trustworthy of the seven until
   that check is done. If `a0` posteriors are genuinely bimodal, a Gaussian summary
   reports a mean between two modes that the posterior actively disfavors.
4. **Add a 6-dimensional sensitivity fit that drops `p_lapse`.** It is the least
   identified parameter, it is not one of the grant claims, and dropping it removes the
   entire PD problem. If the other six contrasts are unchanged, that is a strong
   robustness statement; if they move, the `λ_i` machinery was load-bearing and needs
   reporting in the methods.

## Task 2 results (measured 2026-07-29)

Scaffolding built (`src/sbi_for_diffusion_models/hierarchical/`), 31 tests passing
(`tests/test_hierarchical.py`), and the open `a0` question from Task 1 answered.

**The `a0` question is settled: heavy-tailed, NOT bimodal.** Run
`python scripts/hierarchical_a0_check.py`. For the 10 highest-kurtosis marmoset units, a
2-component Gaussian mixture beats 1 component on BIC in 10/10 cases — but that is not
bimodality. Mode separation is only 0.71 SD, and the density of the fitted mixture at the
plain Gaussian mean is **1.000× its own peak** in the median case: the mean sits exactly on
the mode. Inspecting the marginals directly confirms it — each is a single sharp spike plus
a handful of far-flung draws, and the second mixture component is fitting those outliers,
not a rival mode. Controls behave correctly (0/10 low-kurtosis marmoset units and 0/10
worst human units are called bimodal), so the test does discriminate.

Consequence: **the `a0` contrast is usable**, and the earlier concern that a Gaussian
summary would centre on a disfavoured value is retired. `a0` remains the right thing to
stratify the eventual flow-surrogate check on, but that check is no longer a precondition
for reporting `a0`.

**Robust covariance estimation is now the default**, on measured grounds. Those outlier
draws do not move the mean but they badly inflate the variance:

| dimension | median inflation (raw/robust) | max | units inflated >1.25× |
|---|---|---|---|
| `a0` | 1.128 | **4.26** | **33.4%** |
| `v` | 1.016 | 1.70 | 7.7% |
| all others | ≤1.020 | ≤3.53 | ≤2.4% |

A third of marmoset units would look materially less informative in `a0` than they are,
and be under-weighted in the hierarchy accordingly. Trimming removes that while shifting
the mean by a median of 0.014 robust SDs — i.e. not at all — and as a side benefit lifts
full-division admissibility from 71.1% to **75.6%** (engaged cells 73.6% → 77.6%) and the
`λ` 10th percentile from 0.732 to 0.774. `ROBUST_DEFAULT = True` in `stage1.py`, pinned by
a test so flipping it back cannot happen silently. Pass `robust=False` for the raw
sensitivity arm; the probe reports both side by side so the Task 1 numbers stay auditable.

## Task 3 results (measured 2026-07-29)

The human two-level fit runs and is clean (max R-hat 1.0000, min ESS 2411, zero
divergences, ~73 s). But inspecting the output turned up **two real defects that would have
put a false result in the grant**, both now fixed. Read this section before trusting any
earlier numbers in this file.

### Defect 1: the eigenvalue floor was inert on tightly-scaled dimensions

`EPS_FRAC` was applied as `eps_frac * min(diag(Σ₀⁻¹))` — a single scalar tied to the
*loosest* dimension. `tau` has prior scale 1.5 (precision 0.44) while `v` has scale 0.5
(precision 4.0) and `w_corr`/`w_err` have 0.25 (precision 16). So a floor calibrated to
`tau` never bound on `v`, which is exactly where near-uninformative posteriors live.
Consequence: four subjects whose `v` or `tau` posterior barely improved on the prior
(`var_ratio` 0.74–0.92) got point estimates **up to 63 prior SDs** from the prior mean,
because dividing the prior out of a near-flat likelihood is unstable.

**Fix:** do the division in **prior-standardised coordinates**, where the prior is exactly
`N(0, I)` and `eps_frac` therefore means the same thing in every dimension. The algebra is
provably identical to the raw-coordinate formula (tested), so this is a pure
reparameterisation plus a floor that actually works. It also gives `eps_frac` a clean
interpretation and a hard guarantee: **no direction's measurement variance may exceed
`1/eps_frac` × the prior variance.**

A bonus: because `eigmin(inv(S') − λI) = eigmin(inv(S')) − λ` is exactly linear in `λ`, the
admissible `λ` is now **closed-form** — the bisection search is gone.

`EPS_FRAC` default is now **0.25** (was 0.01). Effect on humans: worst deviation 63.3 → 20.7
prior SDs, max `S̃`/prior-variance 12.2 → exactly 4.0, and `λ < 1` for 4 of 206 subjects.

### Defect 2: a Normal population distribution let a few bad fits distort the results

The first fit reported PMS as **5–10× more variable** than TD in `a0`, `v`, and `tau`. Two of
the ten PMS subjects have degenerate NPE fits: `3yzvkw5451` (`v` 51 prior SDs out,
`var_ratio` 0.89 — `v` essentially unidentified, plus `a0` and `tau` at their bounds) and
`kuoximopyu` (`tau` ≈ 0, 12.5 prior SDs out). With n = 10, one bad fit dominates the
variance. TD and ASD have one such subject each, affecting only `v`.

**Be precise about what was and was not spurious**, because the first draft of this section
overstated it. The PMS heterogeneity finding is **real and survives** — it is the *magnitude*
that was inflated:

| PMS variability vs TD | original (buggy floor, Normal) | fixed floor, Normal | fixed floor, **Student-t** |
|---|---|---|---|
| `a0` | 5.50× | 3.98× | **3.03×** (CrI excludes 0) |
| `v` | 9.65× | 4.22× | **2.67×** (excludes 0) |
| `tau` | 4.99× | 4.08× | **2.21×** (excludes 0) |

So "PMS shows greater between-subject variability in starting point, drift, and non-decision
time" holds — at roughly **2–3×, not 5–10×**. Quote the robust numbers.

What the Normal population *did* fabricate is four other conclusions, which appeared
significant under Normal and do not survive the robust fit:
`ASD` `B` variability, `PMS` `p_lapse` variability, and the `ASD` mean contrasts on `B` and
`tau`. Conversely `PMS` `B` variability (0.54×, PMS *less* variable) only becomes credible
under the robust model.

Defect 1 was part of the cause, and fixing it accounts for roughly half the correction. But
it is not sufficient: `kuoximopyu`'s `tau` ≈ 0 is a *genuine, confidently-estimated* boundary
solution from NPE — a subject who plausibly disengaged — not a division artifact, so no
floor can remove it.

**Strong independent confirmation that the robust model is doing the right thing:** the
fitted `ν` is **3.8 [2.9, 5.0]**, i.e. very heavy tails, decisively rejecting the Normal
population (ν → ∞). And the five most down-weighted units it picks out —
`y8oazcnapm` (u = 89.7), `9fiwtdpoph` (76.5), `kuoximopyu` (31.9), `7k631op0qy` (21.4),
`3yzvkw5451` (21.2) — are exactly the degenerate subjects that had been identified by hand
from the stage-1 diagnostics, which the model never saw.

**Fix:** a robust population distribution, `pop_dist="student_t"`, now the default.
Implemented as a scale mixture (`u_j ~ InvGamma(ν/2, ν/2)`,
`z_j | u_j ~ MVN(μ, u_j Σ)`), which is *exactly* a multivariate t and — the reason this
particular parameterisation was chosen — **preserves the analytic marginalisation** that
makes stage 2 cheap: the observation is `MVN(μ, S_j + u_j Σ)`. Cost is one scalar latent per
unit rather than `D`, and the per-unit `u_j` doubles as an outlier diagnostic
(`unit_downweighting.csv`). `ν` is shared across groups, since 10 PMS subjects cannot
identify a group-specific ν. Between-group contrasts of `log τ` are unaffected by the shared
`ν` factor — it cancels — so only the absolute scale changes interpretation.

### The human result (primary model: `hierarchical/human_robust/`)

Student-t population, `eps_frac` 0.25, robust covariance, shared LKJ correlation.
206 subjects (TD 51, ASD 145, PMS 10). Diagnostics: max R-hat 1.0000, min ESS 1466, zero
divergences. Contrasts are in unconstrained units, positive = group higher than TD.

**Group mean contrasts that exclude zero:**

| group | parameter | median | 95% CrI | reading |
|---|---|---|---|---|
| ASD | `v` | −0.121 | [−0.244, −0.001] | lower drift |
| ASD | `w_corr` | +0.020 | [+0.005, +0.036] | stronger post-correct bias |
| PMS | `B` | −0.405 | [−0.599, −0.200] | lower boundary (strongest, p_dir 0.9995) |
| PMS | `v` | −0.625 | [−1.246, −0.038] | lower drift |
| PMS | `w_corr` | +0.071 | [+0.021, +0.118] | stronger post-correct bias |

**Variability contrasts that exclude zero:** PMS `a0` 3.03×, PMS `v` 2.67×, PMS `tau` 2.21×,
PMS `B` 0.54× (*less* variable), ASD `a0` 1.49×.

**Robust across every model variant tried** (buggy floor, fixed floor, Normal, Student-t) —
these five are the ones to build the grant on: ASD `v` ↓, ASD `w_corr` ↑, PMS `v` ↓,
PMS `B` ↓, PMS `w_corr` ↑.

**Sensitive to the population assumption — do not report without the caveat:** ASD `B` and
ASD `tau` mean contrasts (significant under Normal, not under Student-t; both still
`p_direction` ≈ 0.95–0.97, so "suggestive" is fair and "credible" is not).

Note in natural units the drift gradient is large and monotone: `v` = 0.569 (TD), 0.470
(ASD), 0.145 (PMS). Treat the PMS value with care — it is the parameter with both the
widest CrI and the most down-weighted subjects.

### Stage-2 SBC result, and the caveat it puts on PMS

128 replicates, 42 population scalars, `scripts/hierarchical_validate.py`. Outcome:
**5/42 chi-square rejections against a chance expectation of 2.1** — marginal, and *not*
uniformly distributed. The non-uniformity concentrates almost entirely in the smallest group:

| scalar | chi² p | mean rank (49.5 expected) |
|---|---|---|
| `mu_group[PMS,a0]` | 0.0008 | 55.4 |
| `tau[PMS,v]` | 0.010 | 51.4 |
| `tau[PMS,a0]` | 0.014 | 54.4 |
| `mu_group[TD,w_corr]` | 0.026 | 48.5 |
| `mu_group[PMS,p_lapse]` | 0.034 | 48.4 |

No ASD scalar is rejected. So calibration is **clean at n=145 (ASD), marginal at n=51 (TD),
and genuinely off at n=10 (PMS)** — a coherent, n-dependent pattern, consistent with the
hyperprior exerting real pull on a 10-unit group. Mean ranks above the midpoint indicate the
PMS posteriors sit slightly low relative to truth.

**Consequence for the grant: treat PMS credible-interval WIDTHS as approximate.** The signs
and orderings are stable across every variant tested (two floors × two population
distributions × four hyperprior settings), so the PMS directional claims stand; the interval
arithmetic on that group does not deserve three-decimal confidence. This caveat is printed on
the figure itself (`scripts/hierarchical_report.py`), not just recorded here.

**The power check makes the 5/42 interpretable.** Deliberately misspecifying the fit
(`tau_median_frac` 10× too small) produces **27/42 rejections** on the same machinery. So the
test has strong discrimination, and the scale is:

| | rejections /42 |
|---|---|
| chance floor (calibrated) | 2.1 |
| **the actual fit** | **5** |
| deliberately broken model | 27 |

5 sits far closer to the chance floor than to the broken case. Read that as **mild,
localised mis-calibration in the smallest group — not a broken sampler.** The script prints
`FAIL (calibration)` because its threshold is `n_reject <= max(3, 2·expected)` = 4.2, which
is a judgement call rather than a principled test: P(≥5 | calibrated, 42 *independent* tests)
≈ 0.057, and these 42 scalars are correlated, so the true p is larger still. **Do not treat
that threshold as an oracle** — the pattern in the table above is the finding, not the flag.

### …and the primary Student-t model PASSES, which reframes the above

`hierarchical/sbc_human_robust/`, 96 + 32 replicates, `pop_dist="student_t"`:

| | Normal population (128 rep) | **Student-t, primary (96 rep)** |
|---|---|---|
| chi-square rejections | 5/42 | **2/42** (chance 2.1) |
| KS rejections | 4/42 | **0/42** |
| power check | 27/42 | **26/42** |
| verdict | marginal, PMS-concentrated | **PASS** |

**The PMS mis-calibration was a property of the Normal population model, not of small n.**
Under the Student-t primary, PMS rank means are centred (`mu_group[PMS,a0]` 50.4,
`tau[PMS,w_corr]` 50.8, `tau[PMS,tau]` 45.7 against 49.5 expected) — the systematic upward
drift that flagged the problem under Normal (55.4, 54.4, 51.4) is **gone**. So the earlier
finding is best read as one more symptom of the Normal population being the wrong model,
alongside the inflated variability contrasts.

Consequence: **the PMS interval widths are defensible after all** under the primary model, and
the figure caveat has been updated accordingly. Two honest qualifications remain — 96
replicates has somewhat less power to detect *mild* mis-calibration than 128, and PMS is still
ten subjects, so its magnitudes deserve to be read with the group size in mind.

Note the earlier draft of this section carried the Normal-model caveat onto the figure. That
was corrected once the primary model's SBC landed; if you find a stale figure asserting PMS
mis-calibration, regenerate it with `scripts/hierarchical_report.py`.

### Standing lesson for the marmoset fits

Marmosets will have the same problem, probably worse: per-session fits have far fewer trials
than the pooled human sessions, so more sessions will land on boundary solutions. **Do not
report a marmoset variability contrast without checking `unit_downweighting.csv` first**,
and expect the `p_lapse` dimension — already known to be weakly identified — to be where it
bites.

## Task 4 results (measured 2026-07-29)

`scripts/fit_marmoset_sessions.py`, outputs in `group_outputs_sessions/`. 8.4 min on one
L40S, no retraining, PPC off, checkpoint
`npe_lapse_noleak_ar_mixed_100_090_080_070_060.pt`, `N_POST=5000`, seed 0, no trial floor,
all 6 stages. **2123 of 2130 sessions fit** (WT 1412, Shank3 711; 1453 engaged); the 7
omissions are listed individually in the manifest and explained below.

**Finding 1 — the reconciliation check passes on the means, and fails on the widths, for a
reason worth knowing.** Pooling a cell's per-session `(m̃, S̃)` back through
`Λ = Σ₀⁻¹ + Σᵢ S̃ᵢ⁻¹` reproduces the pooled per-cell posterior mean from
`group_outputs_ar_120k_anylen` with **no systematic offset** (median signed deviation
≤0.07 prior SD in every dimension) and correlations of 0.72–0.98 across the 287 cells.
Median |deviation| is 0.03–0.16 prior SD for six parameters and 0.58 for `p_lapse`; on the
63 cells where every session took `λ=1` it drops to 0.019–0.29. Session selection is
provably identical — trial and session counts match the pooled run exactly in 281/287 cells,
the 6 exceptions being precisely the cells with an omitted session.

It is **not** within Monte Carlo error: MC error on a 5000-draw mean is ~0.002 prior SD, so
these deviations are 19–50× it. The residual is the Gaussian + `λ` approximation, not the
fits: |deviation| scales with the number of `λ<1` sessions in a cell (Spearman 0.22–0.43).

**Finding 2 — the amortized pooled fits do not sharpen with pooled trials, and this is an
argument for the per-session approach.** The pooled per-cell posterior SD is
**0.91–1.05× the median SINGLE-session posterior SD** in every dimension, despite pooling a
median of 6 sessions. The mean-aggregation embedding saturates: averaging 1000 trials
instead of 200 gives a cleaner mean embedding, but the network was trained at `T=512` and
does not convert that into extra precision. Per-session posteriors *do* respond to session
length (Spearman(SD, n_trials) −0.27 to −0.53), so the effect is specific to pooling. This
is why the pooled prediction above is ~2.5× (≈√6) sharper than the reference posterior, and
it means the existing per-cell analysis was discarding most of the evidence in a cell.

**Finding 3 — prior division degrades MORE than Task 1 predicted, and the prediction was
wrong for an instructive reason** (see the correction box under
[Task 1 Finding 3](#task-1-results-measured-2026-07-29): PD does depend on trial count once
you go below the range Task 1 measured). `divide_summary`:
54.6% of sessions admit full division at `λ=1` (per-cell was 75.6%, humans 100%),
`λ` median 1.0, 10th percentile 0.374, min 0.0, 961/2123 below 1 and 45 at exactly 0.
PD rate is **balanced across genotype** (WT 55.5%, Shank3 53.0%) but strongly related to
engagement (engaged 61.4%, disengaged 40.0%) — worth remembering when interpreting `β_eng`.

**Finding 4 — degeneracy is rare and NOT confounded with group.** Sessions whose `m̃` sits
>12 prior SDs from the prior mean in any dimension: **9/2123 (0.42%)** — WT 6/1412 (0.42%),
Shank3 3/711 (0.42%), Fisher p = 1.0. By stage: 100-0 4, randomProb 3, 60-40 1, 70-30 1,
80-20 0, 90-10 0. Eight of the nine load on `v`, one on `tau`, matching the human pattern.
Their median trial count (225) is *higher* than the rest (164), so this is not a
short-session artifact. Three of the nine are one animal (Yertle, all at 100-0).

**Finding 5 — a new failure mode that per-cell fitting never exposed: posterior leakage.**
On a few very short sessions the flow puts essentially no mass inside the prior support, and
`DirectPosterior.sample`'s rejection loop then **never terminates** (measured 0.000%
acceptance; the first attempt at this run hung). The script now samples with a hard budget
(4M draws) and records the acceptance rate for every session. Acceptance is 99.8% at the
median but below 1% for 9 sessions; 7 could not reach 500 in-support draws and are omitted
(1, 1, 1, 6, 7, 10, 12 trials — all ≤12), and 2 were kept with 3115 and 3873 draws. The
omissions lean Shank3 (5 of 7, Fisher p = 0.046) because Nathanial and Poseidon contribute
most of the ultra-short sessions; with 7 events out of 2130 this is not a material threat to
the group comparison, but it should be stated rather than buried.


## ⚠ Data provenance audit — the Task 3 human results were on the WRONG COHORT

Found 2026-07-31 after the PI questioned the PMS count. **All Task 3 human numbers above are
superseded.** They were fitted on 206 subjects (ASD 145 / TD 51 / PMS 10); the correct cohort
is **111 (ASD 71 / TD 33 / PMS 7)**, defined by `passes_our_acc_trial_QC` in
`ALLspecies_trials_FINAL.csv.gz` — a file that is already QC-filtered, so no accuracy
threshold needs re-deriving (the 62% / 67% figures discussed earlier are both moot).

**Root cause, and it was a process failure as much as a data one:** `fit_all_humans.py`
defaulted `DATA_PATH` to a file that does not exist, so runs used an unrecorded env override,
and the old human manifest recorded no input path at all — making the 206-subject fit
unauditable from its own artifacts. Fixed: `src/sbi_for_diffusion_models/provenance.py` now
records resolved path + size + mtime + SHA-256 for every input, stage 2 pulls stage 1's
provenance transitively, and `EXPECT_GROUPS` hard-fails a run whose cohort counts are wrong.

**Marmosets were verified CORRECT** against the same file — identical 49-animal set
(Shank3 15 / WT 34), empty set difference both ways. Marmoset stage 1 did not need redoing.

### Corrected human results (n=111, `hierarchical/human_final_student_t/`)

Diagnostics PASS: max R-hat 1.0100, min ESS 440, zero divergences; cohort gate confirms
71/33/7. Prior division 99.1% full-PD. Note `nu = 7.16 [4.11, 16.31]` versus 3.8 on the wrong
cohort — **proper QC removed much of what the Student-t was compensating for**, which is
itself evidence the two mechanisms were targeting the same bad subjects.

| contrast | n=206 (wrong) | n=111 (correct) | verdict |
|---|---|---|---|
| PMS `v` | −0.63 * | **−0.58 [−0.88, −0.26]** | **SURVIVES** |
| PMS `B` | −0.40 * | **−0.54 [−0.83, −0.23]** | **SURVIVES** |
| ASD `v` | −0.12 * | −0.09 [−0.24, +0.05] | **LOST** |
| ASD `w_corr` | +0.020 * | +0.016 [−0.005, +0.036] | **LOST** |
| PMS `w_corr` | +0.071 * | +0.040 [−0.040, +0.122] | **LOST** |

Variability: PMS `a0` 3.03× → **2.10× (survives)**, PMS `tau` 2.21× → **2.39× (survives)**;
PMS `v` 2.67× and PMS `B` 0.54× and ASD `a0` 1.49× are **LOST**. One NEW claim appears —
ASD `w_err` 1.63× — which was not predicted and should be treated as exploratory.

**What this means:** the entire ASD story was an artifact of including 74 subjects who fail
QC. The surviving human findings are PMS-specific: lower drift, lower boundary, and greater
between-subject variability in starting point and non-decision time. That is a narrower but
defensible claim.

## Why this is cheap: analytic marginalization

Naively, each session's `z_i` is a latent vector, giving 2130 × 7 ≈ 15k latents for
marmosets — slow NUTS geometry. But the session likelihood is Gaussian in `z_i` **and**
the level above it is Gaussian, so `z_i` marginalizes out in closed form. If
`z_i ~ N(η_i, D)` with `D = diag(σ_within²)`, the marginal contribution is just

```
m̃_i  ~  N( η_i ,  S̃_i + D )
```

**So stage 2 has no per-session latents at all.** It is an ordinary Gaussian
measurement-error hierarchical model whose "observations" are the precomputed
`(m̃_i, S̃_i)`. Free parameters are animal-level and population-level only — a few
hundred for marmosets. NUTS runs in **minutes**, which is what makes iterating on model
structure feasible before the deadline.

This also gives the robustness check for free: the naive
**measurement-error formulation** that skips the prior division is the *same code* with
`(m̃_i, S̃_i)` swapped for `(m_i, S_i)`. One flag, `divide_prior: bool`. Report the
prior-divided version as primary.

Per-session `z_i` values, if wanted for figures, are recovered analytically after the
fact (Gaussian conditional) rather than sampled.

## Stage 1 — per-unit NPE posteriors

Amortized posterior evaluation only. No retraining. Same checkpoints as the existing
runs, so results stay comparable to what is already reported.

### The prior-division fraction

Because `Λ_i = S_i⁻¹ − Σ₀⁻¹` is not positive definite for ~29% of marmoset units
([Finding 1](#task-1-results-measured-2026-07-29)), use a per-unit scalar

```
Λ_i(λ) = S_i⁻¹ − λ · Σ₀⁻¹        λ ∈ [0, 1]
λ_i = max{ λ : λ ≤ 1 and eigmin(Λ_i(λ)) > ε }
```

`λ_i = 1` is full prior division (the correct generative semantics); `λ_i = 0` is the
undivided measurement-error form. This is one continuous family that degrades gracefully
instead of an all-or-nothing choice, and it makes the compromise an explicit, reportable
number rather than something hidden in a regularizer.

Measured on the existing marmoset cells: `λ_i = 1` for 71.1% of units, and the 10th
percentile of `λ_i` is 0.73. So the units that need help need only a modest retreat from
full division — no unit collapses to the undivided form.

Requirements on the implementation:

- Store `λ_i` per unit and report its distribution in the manifest. **Never apply it
  silently.**
- `divide_prior: "adaptive" | "full" | "none"` config switch. `"full"` errors out on
  non-PD units rather than fudging them; `"none"` is the measurement-error robustness arm.
  Default `"adaptive"`.
- Because the same code path produces all three, the robustness comparison is a config
  change, not a reimplementation.
- Report contrasts under `"adaptive"` (primary) and `"none"` (sensitivity). If they
  disagree materially, that disagreement is a result to report, not a bug to hide.

### Covariance estimation

`S_i` from 5000 samples. **Robust estimation is the default** (`ROBUST_DEFAULT = True`):
samples beyond 6 robust SDs on any dimension are trimmed before the covariance is formed.
Justification is measured in [Task 2 results](#task-2-results-measured-2026-07-29) — raw
covariance inflates `a0` variance by >1.25× in a third of marmoset units and up to 4.26×,
purely from outlier draws that do not move the mean.

Two things this is **not**: it is not a fix for PD (it only moves 71.1% → 75.6%, so the
`λ_i` mechanism is still doing the real work), and it is not discarding real posterior
structure — Task 2 verified those draws are isolated outliers around a single sharp mode,
not a second mode. Run `robust=False` as a sensitivity arm.

### Humans — already done

`group_outputs_humans/subjects/<id>/posterior.npy`, 206 subjects, `(5000, 7)` each,
model `lapse_noleak_ar_human`. Humans do **one session each** (confirmed in
`src/sbi_for_diffusion_models/load_human.py`), so subject = session and the human
hierarchy is genuinely 2-level. Groups: TD 51, ASD 145, PMS 10. Trials 35–190
(median 188).

**Nothing to run.** Stage 1 for humans is complete.

### Marmosets — new, per-session fits

The existing runs pool all of a cell's sessions into one observation. The hierarchy
needs **one posterior per session**. New script `scripts/fit_marmoset_sessions.py`:

- iterate `(animal, stage, session_datetime)` over all 2130 sessions;
- one NPE posterior per session, `N_POST=5000`, model `lapse_noleak_ar`, seed 0,
  checkpoint `npe_lapse_noleak_ar_mixed_100_090_080_070_060.pt` — identical to
  `group_outputs_ar_120k_anylen` so the two analyses are commensurable;
- write `group_outputs_sessions/animals/<animal>/<stage>/<session>/posterior.npy` plus
  one tidy `all_sessions.csv` carrying `animal, group, stage, session_datetime,
  session_idx, n_trials, accuracy, engaged` and the per-dimension mean/SD;
- reuse `load_marmoset_sessions` with the existing `allowed_sessions` whitelist to
  select a single session at a time — no loader changes needed.

**Include every session, no trial floor.** This is a deliberate change from the
per-cell runs. A short session produces a wide `S̃_i` and is automatically
down-weighted; deleting it instead throws away real information. Trial counts are
median 164, but the tail is thin: 2060/2130 have ≥10 trials, 1951 ≥20, 1673 ≥50. Expect
the very short sessions to be where `Λ_i` fails PD — measure it, don't guess (Task 1).
Sensitivity runs at floors of 0 / 20 / 50 trials.

Cost: 2130 posterior draws with PPC **off**. The 287-cell run with PPC on two stages
took ~75 min, so budget ~30–45 min on one GPU.

## Stage 2 — the hierarchical models

NumPyro 0.19 / JAX 0.8.2 (both already in `.venv`), NUTS, arviz for diagnostics.
All models are fit **jointly across the 7 dimensions** with correlated random effects —
`v` and `B` trade off strongly, and treating dimensions independently would misstate the
contrast uncertainty.

### Marmoset: 3-level, stage as fixed effect, engagement as covariate

Indices: session `i`, animal `a(i)`, group `g(a)`, stage `s(i)`, engagement
`e_i ∈ {0,1}` from the collaborator's labels.

```
m̃_i        ~  N( μ_animal[a(i)] + β_stage[s(i)] + β_gxs[g(a),s(i)] + β_eng·e_i ,
                  S̃_i + diag(σ_within[g(a)]²) )
μ_animal[a] ~  MVN( μ_group[g(a)] , Σ_between[g(a)] )
Σ_between[g] = diag(τ[g]) · Ω · diag(τ[g])            Ω ~ LKJ(2)
μ_group[g]  ~  N( μ₀ , κ·σ₀ )          κ = 3 (weakly informative, default)
log σ_within[g], log τ[g] ~ N( log(0.5·σ₀) , 0.5 )
β_eng       ~  N( 0 , 0.5·σ₀ )
```

Design decisions, all of which an implementing agent must preserve:

- **`σ_within` and `τ` are indexed by group.** This is what makes the
  within-group-variability claim estimable; it is not an optional extra. `Ω` is
  *shared* across groups — 15 Shank3 animals cannot identify a separate 7×7
  correlation matrix.
- **Identifiability of stage terms.** Group main effect lives in `μ_group`. Treatment-code
  the interaction: `β_gxs[WT, s] ≡ 0` for all `s`, and constrain
  `Σ_s β_gxs[Shank3, s] = 0`. Sum-to-zero `β_stage` over the 6 stages. Without both
  constraints the group main effect and the interaction are confounded.
- **All 6 stages including 60-40.** Engagement enters as a covariate rather than a
  filter, which dissolves the 60-40 problem: no session is deleted over a bar that is
  miscalibrated against a ~60% ceiling, and `β_eng` absorbs the engagement effect
  instead. This is strictly better than the engaged-only refit and is the reason that
  option was chosen.
- **Non-centered parameterization** for `μ_animal` (and `β_gxs`), or NUTS will struggle
  with the funnel when `τ` is small.

`hierarchical_stage_as: "factor" | "coherence"` should be a config switch, not a fork of
the code. The coherence variant (stage as the numeric pulse reliability 1.0/0.9/0.8/
0.7/0.6, with per-animal intercept and slope) was considered and not chosen for the
primary analysis, but it is the natural follow-up if the grant wants an
adaptation-failure claim, and randomProb has no clean coherence value so it would need
special handling.

### Human: 2-level

One session per subject, so the subject-level term *is* the observation. As built
(`hierarchical/model.py`, `two_level_model`):

```
m̃_j        ~  MVN( μ_group[g(j)] , S̃_j + u_j · Σ_between[g(j)] )
Σ_between[g] = diag(τ[g]) · Ω · diag(τ[g])        Ω ~ LKJ(2), SHARED across groups
u_j         ~  InvGamma(ν/2, ν/2)                  [pop_dist="student_t", the default]
ν           ~  Gamma(2, 0.1)                       shared across groups
μ_group[g]  ~  N( μ₀ , κ·σ₀ )                      κ = 3
log τ[g]    ~  N( log(0.5·σ₀) , 0.5 )
```

Set `pop_dist="normal"` to drop `u_j` and recover the plain Gaussian population — kept as
the sensitivity arm, not the primary, for the reason in
[Task 3 results](#task-3-results-measured-2026-07-29). Two deviations from this plan's
original sketch, both deliberate: the between-subject covariance uses a shared LKJ
correlation rather than being diagonal (`v` and `B` trade off strongly, and a diagonal
Σ would misstate the contrast uncertainty), and the population is t rather than Normal.

Groups TD / ASD / PMS. Contrasts PMS−TD, ASD−TD, PMS−ASD. **Fit all 206 subjects, do
not apply the PMS QC filter** (which cut 10 → 6): the measurement-error term already
down-weights the low-trial subjects, which is exactly what that filter was a crude
proxy for. Run the QC-filtered version as a sensitivity check so the two can be
compared in the response to reviewers.

## Deliverables

All four grant claims were requested. In priority order:

**1. Within-species group contrasts per parameter.** Posterior of
`Δ = μ_group[Shank3] − μ_group[WT]` and `μ_group[PMS] − μ_group[TD]`, `μ_group[ASD] −
μ_group[TD]`, per dimension: median, 95% CrI, and `P(Δ > 0)`. Report in unconstrained
units *and* back-transformed to natural units at the group mean (the transform is
nonlinear, so back-transform the samples, never the summary). Per-stage marmoset
contrasts are `Δ + β_gxs[Shank3,s]`.

**2. Within-group variability.** Posterior of `log τ[Shank3] − log τ[WT]` (between-animal)
and `log σ_within[Shank3] − log σ_within[WT]` (session-to-session), same summaries. The
session-level one has no analogue in the current analysis at all and is likely the more
novel claim — behavioral *instability* rather than a mean shift.

**3. Cross-species alignment.** Both species share the same 7 parameters and the same
prior, so `z`-space is directly comparable. Compute the joint posterior over
cosine similarity between `Δ_marmoset` and `Δ_human(PMS−TD)` across the 7 dimensions,
plus per-dimension sign-agreement probability. Because both are posteriors, this yields a
posterior over alignment rather than a point statistic.
**Report both raw and standardized (`Δ_d / τ_d`) versions**, and state the caveat
prominently: the human task uses independent-Bernoulli pulses with a coin-flip cascade
and T=200 while the marmoset task uses exclusive XOR pulses
(`_SIMULATION_OVERRIDES` in `model_specs.py`), so identical parameter *names* do not
guarantee identical parameter *meaning* — `v` in particular depends on pulse statistics.

**4. Shrinkage-corrected per-subject estimates.** Posterior of `μ_animal[a]` (marmoset)
and the per-subject conditional (human) to replace the current point estimates in
scatter/violin figures. Include a shrinkage figure — raw NPE mean vs partial-pooled
estimate, with arrow length showing how much each moved — which doubles as a
demonstration of why the hierarchical model matters.

## Validation

Chosen fidelity: **Gaussian surrogate now, flow-surrogate validation after.** Both parts
are in scope; the second is not a grant blocker.

1. **Stage-2-only SBC (do first, cheap).** `scripts/hierarchical_validate.py`. Simulates
   from the model's **own prior predictive** using the real `S̃` and group assignments — so
   there is no separate hand-written simulator that could disagree with the model and make
   SBC test the wrong thing. Refits each replicate and checks rank uniformity for all 42
   population scalars (`mu_group` and `tau` per group per parameter).

   It also runs a **power check**: replicates simulated under one hyperprior and fitted
   under a deliberately wrong one (`tau_median_frac` 10× too small). Those ranks must come
   out non-uniform. Without this, "the ranks looked uniform" is unfalsifiable — a blind test
   passes everything. Verdict logic requires main-pass AND power-fail; otherwise it reports
   INCONCLUSIVE rather than PASS.

   **Important scope limit:** this validates the sampler and the identifiability
   constraints under the model's own assumptions. It does **not** test whether the
   population distribution fits the real data — that is what caught Defect 2 in
   [Task 3 results](#task-3-results-measured-2026-07-29), and it took looking at the
   per-subject estimates, not SBC.
2. **Gaussian-adequacy diagnostic — DONE** (`scripts/hierarchical_probe.py` and
   `scripts/hierarchical_a0_check.py`). Results: `a0` is the offender in marmosets, not
   `p_lapse` as originally guessed; and its heavy tails are outliers around a single mode,
   not bimodality. That downgrades step 4 from a precondition to a nice-to-have.
3. **Full hierarchical SBC (gold standard).** Draw `μ_group → μ_animal → z_session` from
   the hierarchical prior, run the *actual simulator* to make synthetic sessions with
   realistic trial counts, run stage 1 NPE on them, run stage 2, check calibration of
   the group contrasts. This is the only check that validates the whole chain including
   the NPE step. Simulation is cheap; the NPE evaluation dominates. Do it on a reduced
   design (e.g. 12 animals × 6 stages) to keep it overnight-sized.
4. **Flow-surrogate comparison (after the grant).** For a stratified subset of sessions,
   replace the Gaussian `q_i` with a normalizing-flow or KDE surrogate, redo stage 2 via
   MCMC over the per-session latents (no analytic marginalization available), and confirm
   the group contrasts do not move materially. This is the defense if a reviewer
   challenges the Gaussian approximation. **Stratify by `a0` kurtosis**, since Task 1
   identified that as the binding constraint — a subset sampled uniformly would mostly
   contain cells where the Gaussian is already fine and would prove nothing.

Standard NUTS diagnostics on every real fit: R̂ < 1.01, ESS > 400 per population
parameter, zero divergences. A fit that violates these does not get reported.

## Known risks

- **~~`Λ_i` may not be positive definite~~ — MEASURED, and it isn't, for 29% of marmoset
  units.** Resolved by the [`λ_i` mechanism](#the-prior-division-fraction). Residual risk:
  `λ_i < 1` means those units retain part of the NPE prior, which biases their
  contribution slightly toward the prior mean and can mildly *understate* `σ_within`.
  Bounded by the `"none"` sensitivity arm, which errs in the same direction but maximally
  — if primary and `"none"` agree, the bias is not material.
- **`p_lapse` is weakly identified in marmosets** (posterior/prior variance ratio ≥1 in
  20.8% of cells). Do not present a marmoset `p_lapse` group contrast as a finding
  without noting that the prior is doing much of the work. The 6-dimensional sensitivity
  fit exists for this reason.
- **~~`a0` may be bimodal~~ — RESOLVED in Task 2: it is heavy-tailed, not bimodal.** The
  Gaussian mean sits on the mode (density ratio 1.000), so the `a0` contrast is usable.
  Residual risk is only that its uncertainty is somewhat overstated, which is conservative
  — it makes the `a0` contrast harder to call significant, not easier. Robust covariance is
  now the default and removes most of that inflation.
- **Sampling covariance from 5000 draws** gives a noisy 7×7 `S_i`. Consider Ledoit-Wolf
  style shrinkage toward its diagonal; check whether it changes the contrasts.
- **Naming collision: `tau`.** One of the seven model parameters is called `tau`
  (non-decision time) and the hierarchical between-unit scale is also conventionally `τ`. So
  `variability_contrasts.csv` has a row reading `param=tau, quantity=log_tau_ratio`, meaning
  "the between-unit SD *of the non-decision-time parameter*". Interpretable but a genuine
  trap in a grant figure caption. **Rename the model site to `sigma_between` when `model.py`
  is next touched for the three-level model (Task 5)**; renaming now would invalidate the
  in-flight SBC run for no analytic gain.
- **NPE misspecification propagates.** The hierarchy inherits whatever bias the amortized
  posterior has; it quantifies uncertainty, it does not fix bias. The existing PPC panels
  remain the check on that, and this plan does not replace them.
- **Shank3 n=15 animals, PMS n=10 subjects.** Group-specific `τ` and `σ` are estimable
  but weakly. Hyperpriors on the log scales are doing real work — report a prior
  sensitivity analysis on `κ` and on the `log τ` prior width, because a reviewer will ask.
- **`randomProb` has no fixed pulse reliability**, so it is a factor level with no
  coherence value. Fine for the chosen factor coding; a problem for the coherence variant.

## Extending to mice

Not in scope now. What must hold so it is a config change later, not a rewrite:

- **Read `(μ₀, Σ₀)` and the transform per dimension from the prior builder** named by
  `MODEL_NAME` via `select_model` / `model_spec`. Mouse priors are retuned
  (`build_prior_theta_lapse_noleak_ar_mouse`: `v` N(−1.2,0.5), `B` N(0.4,0.35), `tau`
  N(−1.95,0.5)), so anything hardcoded to marmoset values silently corrupts mouse fits.
- **Mice are structurally the marmoset model**: multiple sessions per animal, 3 groups
  (WT / SHANK3-HET / SHANK3-HOM), so the 3-level model generalizes with `n_groups > 2`.
  Write group handling as "iterate over group labels", never "WT vs Shank3".
- **Mouse↔marmoset raw `z` comparison is invalid** because the priors differ, so the
  unconstrained scales are not the same. Only the standardized `Δ/τ` form transfers.
  Encode this as an assertion in the cross-species code: refuse to compute raw alignment
  unless both species resolve to the *same* prior builder, which marmoset and human do
  and mouse does not.
- Mouse task timescale comes from `SPECIES=mouse` in `run_config.py` (`T_MAX=5`,
  `PULSE_INTERVAL=0.1`, `P=50`) and must be set in the environment at fit time.

## File layout

New code, additive — nothing in the existing pipeline changes behavior.

`[x]` exists, `[ ]` still to write.

```
src/sbi_for_diffusion_models/hierarchical/
  [x] __init__.py     public surface; import from here, not submodules
  [x] spec.py         HierarchySpec: species, model_name, level structure, group labels,
                      covariates, stage coding. The single place a new species is
                      described. Also raw_comparable / require_raw_comparable.
  [x] transforms.py   z <-> theta bijectors and (mu0, Sigma0) extraction FROM THE PRIOR
                      BUILDER. No hardcoded constants.
  [x] stage1.py       posterior samples -> (m_i, S_i) -> (m~_i, S~_i); the lam_i search;
                      robust covariance; PD diagnostics; tidy tables for stage 2.
  [x] model.py        two_level_model (human), normal or student_t population.
                      three_level (marmoset/mouse) still to write — Task 5.
  [x] io.py           saved NPE posteriors -> UnitStats -> stage-2 arrays, per species.
                      load_human_units done; marmoset per-session loader is Task 4.
  [x] contrasts.py    group contrasts, tau contrasts, natural-units group levels,
                      shrinkage-corrected estimates, cross-species alignment.
  [ ] report.py       tables + figures.

scripts/
  [x] hierarchical_probe.py      Task 1 feasibility probe (PD rate, lam, Gaussianity)
  [x] hierarchical_a0_check.py   Task 2 a0 bimodality check
  [x] hierarchical_fit.py        stage 2 driver (two-level only so far)
  [x] hierarchical_validate.py   stage-2 SBC, with a power check
  [x] fit_marmoset_sessions.py   stage 1 for marmosets (per-session NPE)
  [ ] hierarchical_report.py     grant tables and figures

  [x] tests/test_hierarchical.py        transforms, priors, prior division, specs
  [x] tests/test_hierarchical_stage2.py model density, contrasts, shrinkage, io

  [ ] submit_fit_marmoset_sessions.sh
  [ ] submit_hierarchical.sh

outputs:
  [x] hierarchical/probe/        Task 1 + 2 diagnostics
  [x] hierarchical/human_robust/ primary human fit (student-t population)
  [x] hierarchical/human_normal/ sensitivity arm (Normal population)
  [x] hierarchical/sbc_human/    stage-2 SBC ranks + verdict
  [x] group_outputs_sessions/    marmoset per-session stage-1 fits
  [ ] hierarchical/<species>/    stage-2 traces (netcdf), contrasts, figures, manifest
```

Note `pytest` must be present in `.venv` (it is declared in `pyproject.toml` but was
missing); install with `uv pip install --python .venv/bin/python "pytest>=9.0.2"`.

Every output directory gets a `manifest.json` recording model name, checkpoint, seed,
`divide_prior`, trial floor, eigenvalue-floor count, and NUTS diagnostics — same
convention as the existing runs.

## Task breakdown

Ordered. Each task states what makes it done.

**Task 1 — feasibility probe. ✅ DONE 2026-07-29.** `scripts/hierarchical_probe.py`,
results in `hierarchical/probe/` and written up in
[Task 1 results](#task-1-results-measured-2026-07-29). Verdict: the approach is viable;
prior division needs the per-unit `λ_i` fraction for marmosets; the PD problem does not
worsen with fewer trials, so per-session stage 1 is safe; `a0` non-Gaussianity replaces
`p_lapse` as the top approximation risk.

**Task 2 — `hierarchical/` scaffolding. ✅ DONE 2026-07-29.** `spec.py`, `transforms.py`,
`stage1.py`, and 31 passing tests in `tests/test_hierarchical.py` covering: `θ → z → θ`
round-trip for all three species' models; the extracted `(μ₀, Σ₀)` against the documented
table; a numerical check that the analytic `(m̃, S̃)` equals `q(z)/π(z)` up to a constant;
`λ = 1` and `λ = 0` endpoints; that `λ_max` is a true supremum and `eigmin` is monotone in
`λ`; that mouse resolves to *different* prior constants (proving nothing is hardcoded); and
that raw cross-species comparison against mouse is refused. The probe now imports the
shared transforms rather than carrying its own copy. `a0` bimodality question answered —
see [Task 2 results](#task-2-results-measured-2026-07-29). Note `pytest` was declared in
`pyproject.toml` but missing from `.venv`; it is now installed.

**Task 3 — human stage 2. ✅ DONE 2026-07-29**, and it earned its keep by exposing two
defects before they reached the grant — see
[Task 3 results](#task-3-results-measured-2026-07-29). Built `model.py`, `io.py`,
`contrasts.py`, `scripts/hierarchical_fit.py`, `scripts/hierarchical_validate.py`, and 16
tests in `tests/test_hierarchical_stage2.py`. Fit is clean (max R-hat 1.0000, min ESS 2411,
zero divergences). Primary output `hierarchical/human_robust/`, sensitivity arm
`hierarchical/human_normal/`.

Deliberate deviations from the original sketch, both justified in the results section:
`EPS_FRAC` 0.01 → 0.25 with the division moved to standardised coordinates, and the
population distribution Normal → Student-t.

Remaining for a full write-up: prior-sensitivity sweep on `κ` and the `log τ` prior width
(the plan already flags this as something a reviewer will ask about, and it matters most for
the 10-subject PMS group), and the `report.py` figures.

**Task 4 — marmoset stage 1. ✅ DONE 2026-07-29.** `scripts/fit_marmoset_sessions.py`,
2123 of 2130 sessions in 8.4 min on one GPU, plus `load_marmoset_session_units` in `io.py`
(which is what Task 5 should consume). Results and caveats in
[Task 4 results](#task-4-results-measured-2026-07-29). The reconciliation check reproduces
the pooled per-cell means with no systematic offset but NOT to within Monte Carlo error —
read Findings 1 and 2 before using the per-session `S̃`, because the pooled fits turn out
not to sharpen with pooled trials at all.

**Task 5 — marmoset stage 2.** Three-level model with the constraints above.
**Done when:** SBC passes, diagnostics clean, and the group / stage×group / `β_eng` /
variability contrasts are written out. Cross-check: the `w_err` group contrast should
point the same way as the current result (Shank3 > WT at 80-20, 70-30, randomProb) —
if it flips, something is wrong and must be explained, not reported.

**Task 6 — cross-species alignment + report.** Cosine-similarity posterior, both raw and
standardized, with the task-difference caveat in the figure caption, not just the text.
Then the grant tables and figures.

**Task 7 — full hierarchical SBC (validation step 3).** Overnight, reduced design. Not a
blocker for a first set of numbers, but required before anything is written up as final.

**Task 8 — flow-surrogate validation (validation step 4).** After the grant.

## Relationship to the engaged-sessions refit

`ENGAGED_REFIT.md` documents the collaborator-requested engaged-only refit, whose result
is that `w_err` is the only parameter with a genotype effect and it survives engagement
matching in all three stages where it was significant (80-20 d=1.10, 70-30 d=1.24,
randomProb d=1.39). That analysis stays as-is — it is what was asked for and it is the
comparison to the previously reported numbers. The hierarchical model **supersedes** it
methodologically by modelling engagement instead of filtering on it, and should reproduce
the same qualitative conclusion with better-calibrated uncertainty. If it does not, that
discrepancy is a finding to investigate, not to paper over.
