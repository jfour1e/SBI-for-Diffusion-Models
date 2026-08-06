# Engaged-sessions-only marmoset refit

Refit of the marmoset WT/Shank3 SBI parameters using only sessions the
collaborator labelled **engaged**, to test whether the group difference in `w_err`
(and the other parameters) survives engagement matching.

Run it with:

```bash
bash submit_fit_marmosets_engaged.sh          # or qsub, same script
```

## Engagement labels

Source: `for_ryan_2026-07-26/for_ryan_2026-07-26/marmoset_session_engagement.csv`
(one row per session; see the accompanying `README_marmoset_session_engagement.md`).

A session is engaged iff **accuracy ≥ 62%** and **≥ 50 responded trials**. The
labels are model-free and whole-session — not GLM-HMM.

Verified against the pipeline's own data source
(`/projectnb/ssmsvi/rsenne/data_marmoset/marmoset_data.csv.gz`):

- all 2130 sessions join 1:1 on `(name, stage, session_datetime)`, no orphans on
  either side, same 49 animals;
- every label reproduces exactly from the trial data under the stated rule;
- that dataset contains no omission trials, so `n_responded == n_trials`.

Genotype is always taken from the trial data, never from the engagement CSV — the
CSV spells it `SHANK3` and the trial data spells it `Shank3`, and taking it from
one place keeps the engaged and baseline tables label-identical.

## What the refit changes, and what it holds fixed

`ENGAGEMENT_CSV` makes `load_marmoset_sessions` apply a session whitelist before
any other gate, so each `(animal, stage)` cell's observation pools only that
cell's engaged sessions. Everything else matches the all-sessions baseline:

| | engaged run | baseline (`group_outputs_ar_120k_anylen`) |
|---|---|---|
| model | `lapse_noleak_ar` | same |
| checkpoint | `npe_lapse_noleak_ar_mixed_100_090_080_070_060.pt` | same |
| seed | 0 | same |
| per-session gate | `MIN_TRIALS=1` | same |
| pooled floor | `MIN_POOLED=64` | same |
| sessions pooled | engaged only | all |

The baseline is deliberately `group_outputs_ar_120k_anylen`, **not**
`group_outputs_ar_120k`. The `anylen` run used the same `MIN_TRIALS=1` +
`MIN_POOLED=64` pooling rule the engaged run needs, so the engagement filter is
the only difference between the two tables. `group_outputs_ar_120k` used a
per-session ≥64 gate and would confound the pooling rule with the filter.

No NPE retraining is involved — the amortized posterior is evaluated on new
observations, so the estimator is identical across both arms.

## The 60-40 caveat

At 60-40 the task ceiling is around 60%, so a flat 62% accuracy bar labels most
sessions disengaged there for reasons that are not disengagement. 60-40 is still
fit (its cells appear in `all_animals_all_stages.csv`) but is held out of the
group-level tests and figures via `TEST_STAGES`, and appears in the comparison
report under a separate "flagged stages" heading.

## Outputs (`group_outputs_engaged/`)

From the fit script — same layout as any other group run:

- `all_animals_all_stages.csv` — one row per `(animal, stage)`, posterior mean and
  SD per parameter, plus `n_sessions` used and `n_sessions_engaged` offered
- `per_stage_group_tests.csv`, `cross_condition_tests.csv`
- `stage_x_group_lines.png`, `stage_x_group_violins.png`, `per_stage/<stage>/*`
- `animals/<animal>/<stage>/` — posterior samples, `summary.txt`, PPC panels
- `manifest.json` — records the engagement CSV and `test_stages`

From `scripts/compare_engaged_vs_all.py`:

- `engaged_vs_all_report.md` — the writeup to read first
- `engaged_vs_all_summary.csv` — per parameter × stage, three arms side by side
- `engaged_vs_all_per_stage.csv` — same with every intermediate statistic
- `engaged_vs_all_paired.csv` — within-animal engaged-minus-all shift
- `engaged_vs_all_<param>.png` — one figure per parameter
- `engagement_summary.csv` — engaged-session fraction per stage × genotype

## How "survives" is decided

Each `(parameter, stage)` gets three arms:

- **all** — every cell in the baseline (the previously reported number)
- **all_matched** — the baseline restricted to the cells the engaged run also fit
- **engaged** — the engaged-only refit

`verdict` compares *engaged* against *all_matched*, so a lost effect is
attributable to the engagement filter rather than to animals dropping out of the
table when they have too few engaged trials. `verdict_vs_all` compares against the
full baseline for reference. An effect "survives" when both arms are significant
at α (default 0.05, Welch t on per-animal posterior means) with the same sign.
`d_shrinkage` reports how much of Cohen's d was lost relative to the matched arm,
which is the quantity to look at when an effect shrinks but holds.
