"""The stage-2 prior must be the prior the STAGE-1 NETWORK was trained with.

Stage 2 recovers each unit's implied likelihood by dividing the stage-1 Gaussian posterior
summary by the prior: `Lambda = inv(S) - inv(Sigma0)`, `h = inv(S) m - inv(Sigma0) mu0`. That
identity holds only when `(mu0, Sigma0)` IS the training prior of the network that produced
`(m, S)`. `hierarchical/spec.py` used to hardcode the v1 model names, so every fit fed by a
v2 network silently divided by the v1 prior (marmoset `v`: N(0, 0.5) vs N(-1.304, 0.395)).

These tests pin the provenance: the name is resolved from the stage-1 `manifest.json`, the
resolution fails loudly rather than defaulting, `hierarchical_fit.py` actually passes
SOURCE_DIR, and any stage-2 fit on disk carries a prior consistent with its own source.
"""
from __future__ import annotations

import glob
import json
import os

import pytest

from sbi_for_diffusion_models.hierarchical.spec import (
    HUMAN_SPEC,
    MARMOSET_SPEC,
    spec_for,
    stage1_model_name,
)
from sbi_for_diffusion_models.hierarchical.transforms import unconstrained_prior

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Stage-2 fits produced BEFORE the spec.py fix, which divided by the v1 prior while consuming
# v2 stage-1 posteriors. Kept on disk for the record; excluded here rather than deleted so the
# check stays green while still failing for anything produced from now on.
PRE_FIX_WRONG_PRIOR = {
    "human_v2ann_6d", "human_v2ann_normal", "human_v2ann_student_t",
    "marmoset_v2ann2_6d", "marmoset_v2ann2_normal", "marmoset_v2ann2_student_t",
}


def _write_stage1(tmp_path, model_name):
    d = tmp_path / model_name
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"model_name": model_name}))
    return str(d)


@pytest.mark.parametrize(
    "species,model_name",
    [("human", "lapse_noleak_ar_human"), ("human", "lapse_noleak_ar_human_v2"),
     ("marmoset", "lapse_noleak_ar"), ("marmoset", "lapse_noleak_ar_v2")],
)
def test_prior_follows_stage1_manifest(tmp_path, species, model_name):
    """The prior a stage-2 fit would divide by matches the stage-1 manifest's model_name."""
    src = _write_stage1(tmp_path, model_name)
    assert stage1_model_name(src) == model_name
    spec = spec_for(species, src)
    assert spec.model_name == model_name
    want = unconstrained_prior(model_name)
    assert spec.prior().loc == want.loc
    assert spec.prior().scale == want.scale


def test_v1_and_v2_priors_actually_differ():
    """Guards the test above from being vacuous."""
    for v1, v2 in [("lapse_noleak_ar", "lapse_noleak_ar_v2"),
                   ("lapse_noleak_ar_human", "lapse_noleak_ar_human_v2")]:
        a, b = unconstrained_prior(v1), unconstrained_prior(v2)
        assert a.loc != b.loc and a.scale != b.scale
        assert not a.same_scale_as(b)


def test_legacy_v1_sources_are_unchanged(tmp_path):
    """Reading from the manifest reproduces the old hardcoded behaviour for v1 stage-1 runs."""
    for spec in (MARMOSET_SPEC, HUMAN_SPEC):
        src = _write_stage1(tmp_path, spec.model_name)
        assert spec_for(spec.name, src) is spec  # identical object, so bit-identical fit


def test_resolution_fails_loudly(tmp_path):
    missing = tmp_path / "no_manifest"
    missing.mkdir()
    with pytest.raises(FileNotFoundError):
        spec_for("human", str(missing))
    with pytest.raises(FileNotFoundError):
        spec_for("human", str(tmp_path / "does_not_exist"))

    nameless = tmp_path / "nameless"
    nameless.mkdir()
    (nameless / "manifest.json").write_text(json.dumps({"n_subjects": 111}))
    with pytest.raises(ValueError, match="no `model_name`"):
        spec_for("human", str(nameless))

    # Wrong species paired with a source dir, and an unregistered network: both must raise,
    # never fall back to the species default.
    with pytest.raises(ValueError, match="not a known human stage-1 model"):
        spec_for("human", _write_stage1(tmp_path, "lapse_noleak_ar_v2"))
    with pytest.raises(ValueError, match="not a known marmoset stage-1 model"):
        spec_for("marmoset", _write_stage1(tmp_path, "lapse_noleak_ar_v3"))


def test_spec_for_without_source_dir_still_works():
    """Callers that only need structure (kinds, level names) must keep working."""
    assert spec_for("marmoset") is MARMOSET_SPEC
    assert spec_for("human") is HUMAN_SPEC


def test_fit_script_passes_source_dir():
    """The call site is the other half of the bug: spec_for(SPECIES) alone reintroduces it."""
    for rel in ("scripts/hierarchical_fit.py", "scripts/hierarchical_validate.py"):
        src = open(os.path.join(REPO, rel)).read()
        assert "H.spec_for(SPECIES, SOURCE_DIR)" in src, rel
        assert "H.spec_for(SPECIES)" not in src, rel


def _stage2_dirs():
    out = []
    for man in sorted(glob.glob(os.path.join(REPO, "hierarchical", "*", "manifest.json"))):
        d = os.path.dirname(man)
        if os.path.basename(d) in PRE_FIX_WRONG_PRIOR:
            continue
        m = json.load(open(man))
        if "prior" in m and m.get("source_dir"):
            out.append((os.path.basename(d), m))
    return out


@pytest.mark.parametrize("name,manifest", _stage2_dirs() or [("<none on disk>", None)])
def test_on_disk_fits_divide_by_their_stage1_prior(name, manifest):
    """Every stage-2 fit on disk: its recorded prior == prior of its stage-1 manifest's model."""
    if manifest is None:
        pytest.skip("no stage-2 fits on disk")
    src = manifest["source_dir"]
    if not os.path.isabs(src):
        src = os.path.join(REPO, src)
    if not os.path.isfile(os.path.join(src, "manifest.json")):
        pytest.skip(f"{name}: stage-1 source {src} not available")
    want = unconstrained_prior(stage1_model_name(src))
    got = manifest["prior"]
    # 6d arms drop p_lapse, so compare only the dimensions the fit actually used.
    idx = [want.param_names.index(p) for p in got["param_names"]]
    assert got["loc"] == pytest.approx([want.loc[i] for i in idx]), name
    assert got["scale"] == pytest.approx([want.scale[i] for i in idx]), name
