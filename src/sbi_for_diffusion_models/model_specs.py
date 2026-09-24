"""Model registry: MODEL_NAME -> (simulator, prior, param_names, ar)."""
from __future__ import annotations

from typing import Callable, Tuple

from .priors import (
    build_prior_theta,
    build_prior_theta_lapse,
    build_prior_theta_noleak,
    build_prior_theta_lapse_noleak,
    build_prior_theta_ar,
    build_prior_theta_noleak_ar,
    build_prior_theta_lapse_ar,
    build_prior_theta_lapse_noleak_ar,
    build_prior_theta_lapse_noleak_mouse,
    build_prior_theta_lapse_noleak_ar_mouse,
    build_prior_theta_lapse_noleak_ar_v2_marmoset,
    build_prior_theta_lapse_noleak_ar_v2_human,
    build_prior_theta_lapse_noleak_v2_marmoset,
    build_prior_theta_lapse_noleak_v2_human,
    build_prior_theta_lapse_noleak_ar_v2_mouse,
    build_prior_theta_lapse_noleak_v2_mouse,
)
from .models.rt_choice_model import (
    simulate_rt_choice_batch,
    simulate_rt_choice_batch_noleak,
    simulate_rt_choice_batch_ar,
    simulate_rt_choice_batch_noleak_ar,
    generate_pulses_torch,
    generate_pulses_human_torch,
    sample_p_success_human_cascade,
)
from .models.lapse_rt_choice_model import (
    simulate_rt_choice_batch_lapse,
    simulate_rt_choice_batch_lapse_noleak,
    simulate_rt_choice_batch_lapse_ar,
    simulate_rt_choice_batch_lapse_noleak_ar,
)


_MODEL_SPECS: dict[str, tuple[Callable, Callable, Tuple[str, ...], bool]] = {
    "base": (
        simulate_rt_choice_batch,
        build_prior_theta,
        ("a0", "lam", "v", "B", "tau"),
        False,
    ),
    "lapse": (
        simulate_rt_choice_batch_lapse,
        build_prior_theta_lapse,
        ("a0", "lam", "v", "B", "tau", "p_lapse"),
        False,
    ),
    "base_noleak": (
        simulate_rt_choice_batch_noleak,
        build_prior_theta_noleak,
        ("a0", "v", "B", "tau"),
        False,
    ),
    "lapse_noleak": (
        simulate_rt_choice_batch_lapse_noleak,
        build_prior_theta_lapse_noleak,
        ("a0", "v", "B", "tau", "p_lapse"),
        False,
    ),
    "base_ar": (
        simulate_rt_choice_batch_ar,
        build_prior_theta_ar,
        ("a0", "lam", "v", "B", "tau", "w_corr", "w_err"),
        True,
    ),
    "lapse_ar": (
        simulate_rt_choice_batch_lapse_ar,
        build_prior_theta_lapse_ar,
        ("a0", "lam", "v", "B", "tau", "p_lapse", "w_corr", "w_err"),
        True,
    ),
    "base_noleak_ar": (
        simulate_rt_choice_batch_noleak_ar,
        build_prior_theta_noleak_ar,
        ("a0", "v", "B", "tau", "w_corr", "w_err"),
        True,
    ),
    "lapse_noleak_ar": (
        simulate_rt_choice_batch_lapse_noleak_ar,
        build_prior_theta_lapse_noleak_ar,
        ("a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"),
        True,
    ),
    # human task overrides come from `simulation_overrides_for`
    "lapse_noleak_ar_human": (
        simulate_rt_choice_batch_lapse_noleak_ar,
        build_prior_theta_lapse_noleak_ar,
        ("a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"),
        True,
    ),
    "lapse_noleak_human": (
        simulate_rt_choice_batch_lapse_noleak,
        build_prior_theta_lapse_noleak,
        ("a0", "v", "B", "tau", "p_lapse"),
        False,
    ),
    # mouse: timescale comes from SPECIES=mouse in run_config
    "lapse_noleak_mouse": (
        simulate_rt_choice_batch_lapse_noleak,
        build_prior_theta_lapse_noleak_mouse,
        ("a0", "v", "B", "tau", "p_lapse"),
        False,
    ),
    "lapse_noleak_ar_mouse": (
        simulate_rt_choice_batch_lapse_noleak_ar,
        build_prior_theta_lapse_noleak_ar_mouse,
        ("a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"),
        True,
    ),
    # ---- prior version v2 (priors.PRIOR_SPEC_V2); same simulators as above ----
    "lapse_noleak_ar_v2": (
        simulate_rt_choice_batch_lapse_noleak_ar,
        build_prior_theta_lapse_noleak_ar_v2_marmoset,
        ("a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"),
        True,
    ),
    "lapse_noleak_ar_human_v2": (
        simulate_rt_choice_batch_lapse_noleak_ar,
        build_prior_theta_lapse_noleak_ar_v2_human,
        ("a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"),
        True,
    ),
    "lapse_noleak_v2": (
        simulate_rt_choice_batch_lapse_noleak,
        build_prior_theta_lapse_noleak_v2_marmoset,
        ("a0", "v", "B", "tau", "p_lapse"),
        False,
    ),
    "lapse_noleak_human_v2": (
        simulate_rt_choice_batch_lapse_noleak,
        build_prior_theta_lapse_noleak_v2_human,
        ("a0", "v", "B", "tau", "p_lapse"),
        False,
    ),
    "lapse_noleak_ar_mouse_v2": (
        simulate_rt_choice_batch_lapse_noleak_ar,
        build_prior_theta_lapse_noleak_ar_v2_mouse,
        ("a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err"),
        True,
    ),
    "lapse_noleak_mouse_v2": (
        simulate_rt_choice_batch_lapse_noleak,
        build_prior_theta_lapse_noleak_v2_mouse,
        ("a0", "v", "B", "tau", "p_lapse"),
        False,
    ),
}

PRIOR_VERSION_OF: dict[str, str] = {
    name: ("v2" if name.endswith("_v2") else "v1") for name in _MODEL_SPECS
}


def prior_version_of(model_name: str) -> str:
    """"v1" or "v2" -- which prior generation `model_name` was built with."""
    if model_name not in _MODEL_SPECS:
        raise ValueError(f"Unknown MODEL_NAME={model_name!r}")
    return PRIOR_VERSION_OF[model_name]

MODEL_NAMES = tuple(_MODEL_SPECS.keys())


# Task-specific simulation overrides; unlisted models use the defaults.
_HUMAN_TASK_OVERRIDES = dict(
    num_trials_per_session=200,
    pulse_generator_fn=generate_pulses_human_torch,
    p_success_per_trial_fn=sample_p_success_human_cascade,
)

_SIMULATION_OVERRIDES: dict[str, dict] = {
    "lapse_noleak_ar_human": dict(_HUMAN_TASK_OVERRIDES),
    "lapse_noleak_human": dict(_HUMAN_TASK_OVERRIDES),
    "lapse_noleak_ar_human_v2": dict(_HUMAN_TASK_OVERRIDES),
    "lapse_noleak_human_v2": dict(_HUMAN_TASK_OVERRIDES),
}


def simulation_overrides_for(model_name: str) -> dict:
    """Return task-specific simulation overrides for `model_name`.

    Keys (all optional):
      num_trials_per_session: int   override cfg.NUM_TRIALS_OBS for this model
      pulse_generator_fn: Callable  used in place of generate_pulses_torch
      p_success_per_trial_fn: Callable  sample fresh p_R per trial (vs per session)
    """
    return dict(_SIMULATION_OVERRIDES.get(model_name, {}))


def select_model(model_name: str):
    """Return (simulate_batch_fn, prior_theta, param_names, model_tag, autoregressive)."""
    if model_name not in _MODEL_SPECS:
        raise ValueError(
            f"Unknown MODEL_NAME={model_name!r}. Options: {list(MODEL_NAMES)}"
        )
    sim_fn, prior_builder, param_names, ar = _MODEL_SPECS[model_name]
    return sim_fn, prior_builder(), param_names, model_name, ar


def model_spec(model_name: str):
    """Return the raw spec tuple (sim_fn, prior_builder, param_names, ar) without instantiating prior."""
    if model_name not in _MODEL_SPECS:
        raise ValueError(
            f"Unknown MODEL_NAME={model_name!r}. Options: {list(MODEL_NAMES)}"
        )
    return _MODEL_SPECS[model_name]
