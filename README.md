# SBI-for-Diffusion-Models

Neural posterior estimation (NPE, via [`sbi`](https://github.com/sbi-dev/sbi)) for a
bounded pulse accumulator fit to reaction times and choices from a pulse-based
decision task. Marmoset, human and mouse data share the same machinery.

## Model

A Brownian accumulator between absorbing bounds at `0` and `B`, kicked by `v · s_k`
at each pulse, with a non-decision time, a lapse mode, and a start point shifted by
the previous trial's choice and outcome. The production model is `lapse_noleak_ar`:

| param | support | meaning |
|---|---|---|
| `a0` | (0, 1) | starting point, as a fraction of `B` |
| `v` | (0, ∞) | per-pulse evidence kick |
| `B` | (0, ∞) | decision boundary |
| `tau` | (0, 1) s | non-decision time |
| `p_lapse` | (0, 1) | probability of a uniform-random response |
| `w_corr` | ℝ | start-point shift after a correct trial |
| `w_err` | ℝ | start-point shift after an error |

Model variants and species-specific settings are selected with `MODEL_NAME` and
`SPECIES`. See `src/sbi_for_diffusion_models/model_specs.py` and `run_config.py`.

## Installation

Requires Python ≥ 3.11 and [`uv`](https://github.com/astral-sh/uv).

```bash
uv venv .venv
source .venv/bin/activate
uv sync
```

The stage-2 hierarchical scripts (`scripts/hierarchical_*.py`) also need `jax` and
`numpyro`, which `pyproject.toml` does not list.

## Pipeline

1. Pre-simulate a training corpus (CPU; one chunk per array task):
   ```bash
   MODEL_NAME=lapse_noleak_ar_v2 N_SESSIONS=... CHUNK_INDEX=0 python pre_simulate.py
   ```
2. Train the NPE from the corpus (GPU):
   ```bash
   MODEL_NAME=lapse_noleak_ar_v2 NPE_NUM_STEPS=... python train_from_corpus.py
   ```
   `train_mixed_npe.py` simulates on the fly instead, and is the CPU / quick-iteration path.
3. Fit data:
   - marmoset: `scripts/fit_all_marmosets_all_stages.py`, `scripts/fit_marmoset_sessions.py`
   - human: `scripts/fit_all_humans.py`
   - mouse: `scripts/fit_all_mice.py`
4. Stage-2 population model: `scripts/hierarchical_fit.py`, then
   `scripts/hierarchical_validate.py` and `scripts/hierarchical_report.py`.

Diagnostics: `scripts/prior_predictive_check.py`, `scripts/posterior_update_check.py`,
`scripts/rt_choice_pipeline_sbc.py`, `scripts/score_npe_checkpoint.py`.

## Configuration

Hyperparameters live in `src/sbi_for_diffusion_models/run_config.py`, and most can be
overridden with environment variables. `SPECIES` sets the task timescale (pulse interval,
`T_MAX`, number of pulses). It must be the same at training and fitting time.

## Tests

```bash
pytest tests
```
