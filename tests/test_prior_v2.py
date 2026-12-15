"""Tests for the versioned (v1 / v2) NPE priors.

The v2 priors are data-calibrated per species from the stage-1 per-unit fits.
They exist as SEPARATE model names, not as edits to the v1 constants, because
every existing checkpoint, corpus, `group_outputs_*` fit and the passing
two-stage SBC was produced under v1 and must stay reproducible. These tests pin
both halves of that contract: v1 is byte-for-byte unchanged, and v2 is what the
derivation says it is (including its coverage guarantee over the real cohorts).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import torch

from sbi_for_diffusion_models.model_specs import (
    MODEL_NAMES,
    prior_version_of,
    select_model,
    simulation_overrides_for,
)
from sbi_for_diffusion_models.priors import (
    PARAM_KINDS,
    PRIOR_SPEC_V2,
    PRIOR_VERSIONS,
    build_prior_v2,
)
from sbi_for_diffusion_models.hierarchical.transforms import (
    to_unconstrained,
    unconstrained_prior,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AR_PARAMS = ("a0", "v", "B", "tau", "p_lapse", "w_corr", "w_err")

# The v1 (loc, scale) that every existing artefact was produced under. If a test
# here fails, an existing checkpoint has been silently invalidated.
V1_LAPSE_NOLEAK_AR = {
    "a0": (0.0, 0.5),
    "v": (0.0, 0.5),
    "B": (1.0, 0.35),
    "tau": (0.0, 1.5),
    "p_lapse": (-3.0, 0.7),
    "w_corr": (0.0, 0.25),
    "w_err": (0.0, 0.25),
}

# species -> (v1 model, v2 model, per-unit fit CSV)
SPECIES = {
    "marmoset": (
        "lapse_noleak_ar",
        "lapse_noleak_ar_v2",
        os.path.join(ROOT, "group_outputs_ar_120k_anylen", "all_animals_all_stages.csv"),
    ),
    "human": (
        "lapse_noleak_ar_human",
        "lapse_noleak_ar_human_v2",
        os.path.join(ROOT, "group_outputs_humans_final", "all_subjects.csv"),
    ),
}

# From the derivation rule: no observed unit may sit beyond this many prior SDs,
# and no parameter may be narrowed by more than this factor relative to v1.
MAX_UNIT_Z = 2.5
MAX_NARROWING = 2.0


# --------------------------------------------------------------- v1 stays put

@pytest.mark.parametrize("model_name", ["lapse_noleak_ar", "lapse_noleak_ar_human"])
def test_v1_prior_unchanged(model_name):
    p = unconstrained_prior(model_name)
    assert p.param_names == AR_PARAMS
    for name in AR_PARAMS:
        i = p.index_of(name)
        loc, scale = V1_LAPSE_NOLEAK_AR[name]
        assert p.loc[i] == pytest.approx(loc), name
        assert p.scale[i] == pytest.approx(scale), name


def test_v1_marmoset_and_human_still_share_one_prior():
    """What makes the raw cross-species contrasts in `hierarchical/` valid."""
    assert unconstrained_prior("lapse_noleak_ar").same_scale_as(
        unconstrained_prior("lapse_noleak_ar_human")
    )


def test_prior_version_of_labels_every_model():
    assert set(PRIOR_VERSIONS) == {"v1", "v2"}
    for name in MODEL_NAMES:
        assert prior_version_of(name) in PRIOR_VERSIONS
        assert prior_version_of(name) == ("v2" if name.endswith("_v2") else "v1")


def test_prior_version_of_rejects_unknown_model():
    with pytest.raises(ValueError):
        prior_version_of("no_such_model")


# ------------------------------------------------------------------ v2 shape

def test_v2_spec_covers_all_species_and_all_params():
    assert set(PRIOR_SPEC_V2) == {"human", "marmoset", "mouse"}
    for species, spec in PRIOR_SPEC_V2.items():
        assert set(spec) == set(AR_PARAMS), species
        for name, (loc, scale) in spec.items():
            assert np.isfinite(loc), (species, name)
            assert scale > 0, (species, name)


@pytest.mark.parametrize("species", sorted(SPECIES))
def test_v2_model_matches_the_spec_table(species):
    _v1, v2_name, _csv = SPECIES[species]
    p = unconstrained_prior(v2_name)
    assert p.param_names == AR_PARAMS
    for name in AR_PARAMS:
        i = p.index_of(name)
        loc, scale = PRIOR_SPEC_V2[species][name]
        assert p.loc[i] == pytest.approx(loc), name
        assert p.scale[i] == pytest.approx(scale), name
        assert p.kinds[i] == PARAM_KINDS[name], name


def test_v2_species_do_not_share_one_setting():
    """Human and marmoset differ and must never collapse to a single prior."""
    m = unconstrained_prior("lapse_noleak_ar_v2")
    h = unconstrained_prior("lapse_noleak_ar_human_v2")
    assert not m.same_scale_as(h)
    assert not m.same_scale_as(unconstrained_prior("lapse_noleak_ar"))
    assert not h.same_scale_as(unconstrained_prior("lapse_noleak_ar_human"))


def test_v2_noar_models_are_the_ar_marginals_minus_the_weights():
    for species, ar_name, noar_name in (
        ("marmoset", "lapse_noleak_ar_v2", "lapse_noleak_v2"),
        ("human", "lapse_noleak_ar_human_v2", "lapse_noleak_human_v2"),
    ):
        keep = ("a0", "v", "B", "tau", "p_lapse")
        assert unconstrained_prior(ar_name).subset(keep).same_scale_as(
            unconstrained_prior(noar_name)
        ), species


def test_v2_human_models_keep_the_human_task_overrides():
    """Without these the human v2 model would be trained on the marmoset task."""
    for name in ("lapse_noleak_ar_human_v2", "lapse_noleak_human_v2"):
        ov = simulation_overrides_for(name)
        assert ov["num_trials_per_session"] == 200
        assert ov["pulse_generator_fn"].__name__ == "generate_pulses_human_torch"
        assert ov["p_success_per_trial_fn"].__name__ == "sample_p_success_human_cascade"
    assert simulation_overrides_for("lapse_noleak_ar_v2") == {}


def test_build_prior_v2_rejects_bad_species_and_params():
    with pytest.raises(ValueError):
        build_prior_v2("no_such_species", AR_PARAMS)
    with pytest.raises(ValueError):
        build_prior_v2("human", ("a0", "lam"))


@pytest.mark.parametrize("model_name", ["lapse_noleak_ar_v2", "lapse_noleak_ar_human_v2"])
def test_v2_samples_are_in_support(model_name):
    _sim, prior, names, _tag, _ar = select_model(model_name)
    s = prior.sample((512,))
    assert s.shape == (512, len(names))
    assert torch.isfinite(s).all()
    for i, name in enumerate(names):
        col = s[:, i]
        if PARAM_KINDS[name] == "sigmoid":
            assert ((col > 0) & (col < 1)).all(), name
        elif PARAM_KINDS[name] == "exp":
            assert (col > 0).all(), name


# ------------------------------------------------- v2 against the real cohort

@pytest.mark.parametrize("species", sorted(SPECIES))
def test_every_real_unit_is_inside_the_v2_prior(species):
    """The coverage guarantee: no fitted subject beyond MAX_UNIT_Z prior SDs."""
    v1_name, v2_name, csv = SPECIES[species]
    if not os.path.exists(csv):
        pytest.skip(f"{csv} not present")
    df = pd.read_csv(csv)
    p2 = unconstrained_prior(v2_name)
    z = to_unconstrained(df[list(AR_PARAMS)].to_numpy(float), p2.kinds)
    worst = np.abs(z - p2.loc_arr).max(axis=0) / p2.scale_arr
    assert (worst <= MAX_UNIT_Z + 1e-6).all(), dict(zip(AR_PARAMS, worst.round(3)))

    # ...and v2 puts the cohort strictly closer to the prior centre than v1 did,
    # which is the whole point of the recalibration.
    p1 = unconstrained_prior(v1_name)
    worst_v1 = np.abs(z - p1.loc_arr).max(axis=0) / p1.scale_arr
    assert worst.max() < worst_v1.max()


@pytest.mark.parametrize("species", sorted(SPECIES))
def test_v2_never_narrows_a_parameter_more_than_twice(species):
    v1_name, v2_name, _csv = SPECIES[species]
    p1, p2 = unconstrained_prior(v1_name), unconstrained_prior(v2_name)
    ratio = p1.scale_arr / p2.scale_arr
    assert (ratio <= MAX_NARROWING + 1e-6).all(), dict(zip(AR_PARAMS, ratio.round(3)))


def test_v2_is_not_a_blanket_narrowing():
    """Human B was too NARROW under v1 (fitted spread 1.27x the prior scale)."""
    h1 = unconstrained_prior("lapse_noleak_ar_human")
    h2 = unconstrained_prior("lapse_noleak_ar_human_v2")
    assert h2.scale[h2.index_of("B")] > h1.scale[h1.index_of("B")]
    m1 = unconstrained_prior("lapse_noleak_ar")
    m2 = unconstrained_prior("lapse_noleak_ar_v2")
    for name in ("a0", "B", "p_lapse"):
        assert m2.scale[m2.index_of(name)] > m1.scale[m1.index_of(name)], name
    # ...while `v`, the parameter whose recovery collapsed, is re-centred low.
    assert m2.loc[m2.index_of("v")] < m1.loc[m1.index_of("v")] - 1.0
    assert h2.loc[h2.index_of("v")] < h1.loc[h1.index_of("v")] - 0.5
