# Data-provenance audit + human refit

**Why this exists:** the human results in `HIERARCHICAL_PLAN.md` (Task 3) were computed on
the **wrong cohort**. They must be withdrawn and redone. This file is the brief for fixing it
and for auditing every filtering decision across both species so it cannot happen again.

## The error, established

| | fitted (wrong) | correct |
|---|---|---|
| human total | **206** | **111** |
| ASD | 145 | **71** |
| TD | 51 | **33** |
| PMS | 10 | **7** |

The correct cohort is exactly what `ALLspecies_trials_FINAL.csv.gz` contains:

```python
d = pd.read_csv("ALLspecies_trials_FINAL.csv.gz", low_memory=False)
h = d[d.specie.str.contains("Human")]        # NOTE: column is `specie`, subject is `name`
h.groupby("group").name.nunique()            # -> ASD 71, TD 33, PMS 7   total 111
h.passes_our_acc_trial_QC.all()              # -> True; the file is ALREADY QC-filtered
```

So the intended QC is **pre-applied in that file** via `passes_our_acc_trial_QC`. There is no
accuracy threshold to re-derive and no cutoff to argue about — use the file, keep every row.
(The PI mentioned a 67% criterion and an older note says 62%; both are moot if the flag is
authoritative. **Confirm** the flag reproduces 111/71/33/7 — it does — and record that as the
inclusion rule.)

### How it happened, and the process bug to fix

- `scripts/fit_all_humans.py` has `DATA_PATH` defaulting to
  `.../ALLspecies_trials_combined.csv`, **which does not exist at that path**. So every human
  run used an unrecorded `DATA_PATH` override.
- `group_outputs_humans/manifest.json` records **no data path at all** — its keys are only
  model/sample settings. So the provenance of the 206-subject fit is unrecoverable from the
  artifacts.
- **Fix this as part of the work:** every manifest must record the resolved input path, its
  size and mtime, and a content hash, plus the resulting per-group counts. A run whose cohort
  counts do not match the expected numbers should fail loudly, not proceed.

## Marmosets: cohort is CORRECT — do not redo stage 1

Verified: `ALLspecies_trials_FINAL.csv.gz` marmosets = **49 animals, Shank3 15 / WT 34**, and
the set difference against what we fitted is **empty in both directions**. The three-level fit
currently running is on the right animals.

One loose end to reconcile (small, but do it):
- FINAL has **2124** marmoset sessions.
- `marmoset_data.csv.gz` (what Task 4 actually read) had **2130**.
- Task 4 fitted **2123** (7 omitted for posterior leakage, all ≤12 trials).

Explain the 2130 → 2124 difference. If FINAL drops 6 sessions the other file keeps, decide
which is authoritative and say so. Do **not** silently re-fit 2123 sessions from a different
source without establishing they are the same sessions.

## What to do

### 1. Audit (report, no changes yet)

Trace every inclusion/exclusion decision from raw file to final contrast, for both species:
- which file each stage actually read (stage 1 human, stage 1 marmoset, engagement labels);
- every filter applied and where in code it lives (`min_trials`, `MIN_POOLED`, engagement
  thresholds, `eps_frac` λ handling, the 7 leakage omissions);
- for each, whether it is intended, and whether it differs between species.

The PI's specific worry is that **effects are driven by inconsistent filtering**. Answer that
question directly with evidence, not reassurance.

### 2. Refit humans on the correct cohort — full pipeline

Stage 1 is per-subject amortized NPE and must be **re-run**, because the 206-subject
posteriors in `group_outputs_humans/` include 95 subjects that should not be there and may
also have been built from different trial-level data for the subjects that overlap.

- Check first whether the 111 correct subjects are a strict subset of the 206 by ID **and**
  whether their trial data is identical. If yes, stage 1 could in principle be subset rather
  than re-run — but only if the trials match exactly. Verify, don't assume.
- Write to a NEW directory (`group_outputs_humans_final/`), do not overwrite the old one; the
  old one is evidence for the audit.
- Then stage 2: `SPECIES=human` through `scripts/hierarchical_fit.py`, both the `student_t`
  primary and the `normal` sensitivity arm, then `scripts/hierarchical_report.py`.

### 3. Report which effects survive

The Task 3 headline was five contrasts that held across every model variant:
ASD `v`↓, ASD `w_corr`↑, PMS `v`↓, PMS `B`↓, PMS `w_corr`↑, plus PMS between-subject
variability 2–3× in `a0`/`v`/`tau`. **State plainly which of these survive on n=111 and which
do not.** With PMS dropping 10 → 7 the variability claim is the most exposed.

Do not soften a loss. A contrast that disappears is the most important thing you can report.

## Gotchas that still apply

All of these are measured and documented in `HIERARCHICAL_PLAN.md` — read its Task 1–4
results sections, including the two ⚠ correction boxes:

1. Keep `eps_frac=0.25` and `robust=True`. Both guard specific measured bugs.
2. Keep `pop_dist="student_t"` as primary. A Normal population fabricated a 5–10× PMS
   variability finding that was really 2–3×.
3. Always report `divide_summary` and the `u` down-weighting with any variability contrast.
4. Two of the ten original PMS subjects had degenerate NPE fits (`3yzvkw5451`,
   `kuoximopyu`). **Check whether they are in the correct 7.** If the QC flag already
   excludes them, that is worth stating — it would mean the robust machinery and the proper
   QC agree, which is reassuring rather than redundant.
5. Use `CHAIN_METHOD=parallel` (already the default) — NSLOTS=4 gives ~4 chains in parallel.
   JAX here is CPU-only; the GPU is for Torch/NPE stage 1 only.
6. `PYTHONUNBUFFERED=1` on every long run.

## Acceptance criteria

1. Audit report written into `HIERARCHICAL_PLAN.md` as a "Data provenance audit" section:
   what each stage read, every filter, and an explicit verdict on whether filtering
   inconsistency could be driving any reported effect.
2. Human refit on exactly 111 subjects (71/33/7), with the manifest recording the input path
   and content hash and the per-group counts, and a hard check that they match 71/33/7.
3. Diagnostics clean (R-hat ≤ 1.01, ESS ≥ 400, zero divergences), `divide_summary` and `u`
   reported.
4. A before/after table: every Task 3 contrast on n=206 vs n=111, with survival marked.
5. Figures regenerated from the corrected fit.
6. `.venv/bin/python -m pytest tests/ -q` still passes (175 currently).
7. The marmoset session-count reconciliation (2130 / 2124 / 2123) explained.

## Out of scope

- Re-running marmoset stage 1 (cohort verified correct) — unless the session reconciliation
  shows the source files genuinely disagree, in which case report it and ask before refitting.
- Mice (838k rows in FINAL) — later.
- Task 6 cross-species alignment — but note it now depends on the corrected human fit.
