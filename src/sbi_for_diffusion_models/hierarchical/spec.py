"""Per-species description of the hierarchical model structure (HierarchySpec)."""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass

from .transforms import UnconstrainedPrior, unconstrained_prior

STAGE_CODINGS = ("factor", "coherence")

STAGE1_MANIFEST = "manifest.json"


@dataclass(frozen=True)
class HierarchySpec:
    """Structure of one species' hierarchical model. `levels` is ordered innermost-first."""

    name: str
    model_name: str
    levels: tuple[str, ...]
    group_labels: tuple[str, ...]
    reference_group: str
    # Columns expected in the stage-1 table.
    unit_col: str
    subject_col: str
    group_col: str
    stage_col: str | None = None
    stage_levels: tuple[str, ...] = ()
    stage_coding: str = "factor"
    # Numeric pulse reliability per stage, for stage_coding="coherence".
    stage_coherence: tuple[tuple[str, float], ...] = ()
    covariates: tuple[str, ...] = ()
    # Allowed stage-1 network names; `for_stage1` checks the manifest's model_name against these.
    stage1_model_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.reference_group not in self.group_labels:
            raise ValueError(
                f"{self.name}: reference_group {self.reference_group!r} not in "
                f"group_labels {self.group_labels}"
            )
        if self.stage_coding not in STAGE_CODINGS:
            raise ValueError(
                f"{self.name}: stage_coding must be one of {STAGE_CODINGS}, "
                f"got {self.stage_coding!r}"
            )
        if self.stage_col is None and self.stage_levels:
            raise ValueError(f"{self.name}: stage_levels given but stage_col is None")
        if len(self.levels) < 2:
            raise ValueError(f"{self.name}: need at least unit and group levels")
        unknown = {s for s, _ in self.stage_coherence} - set(self.stage_levels)
        if unknown:
            raise ValueError(
                f"{self.name}: stage_coherence names unknown stages {sorted(unknown)}"
            )
        if self.model_name not in self.stage1_model_names:
            raise ValueError(
                f"{self.name}: model_name {self.model_name!r} is not in stage1_model_names "
                f"{self.stage1_model_names}"
            )

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    @property
    def has_subject_level(self) -> bool:
        """True when units nest inside subjects (marmoset/mouse), False for humans."""
        return self.unit_col != self.subject_col

    @property
    def contrast_groups(self) -> tuple[str, ...]:
        """Non-reference groups, i.e. the groups a contrast is formed for."""
        return tuple(g for g in self.group_labels if g != self.reference_group)

    def prior(self) -> UnconstrainedPrior:
        """The unconstrained prior for this species' model. Read from the registry."""
        return unconstrained_prior(self.model_name)

    def for_stage1(self, source_dir: str | os.PathLike) -> HierarchySpec:
        """This spec with `model_name` taken from the stage-1 manifest in `source_dir`."""
        got = stage1_model_name(source_dir)
        if got not in self.stage1_model_names:
            raise ValueError(
                f"stage-1 run {os.fspath(source_dir)!r} was fitted with model_name {got!r}, "
                f"which is not a known {self.name} stage-1 model "
                f"{self.stage1_model_names}. Either the wrong SPECIES is paired with this "
                f"SOURCE_DIR, or a new network needs adding to "
                f"{self.name.upper()}_SPEC.stage1_model_names in hierarchical/spec.py. "
                f"Refusing to guess: dividing out the wrong prior silently corrupts every "
                f"stage-2 contrast."
            )
        if got == self.model_name:
            return self
        return dataclasses.replace(self, model_name=got)

    def coherence_of(self, stage: str) -> float | None:
        return dict(self.stage_coherence).get(stage)

    def stages_without_coherence(self) -> tuple[str, ...]:
        have = {s for s, _ in self.stage_coherence}
        return tuple(s for s in self.stage_levels if s not in have)


MARMOSET_SPEC = HierarchySpec(
    name="marmoset",
    model_name="lapse_noleak_ar",
    levels=("session", "animal", "group"),
    group_labels=("WT", "Shank3"),
    reference_group="WT",
    unit_col="session_datetime",
    subject_col="animal",
    group_col="group",
    stage_col="stage",
    stage_levels=("100-0", "90-10", "80-20", "70-30", "60-40", "randomProb"),
    stage_coding="factor",
    # randomProb has no single coherence value.
    stage_coherence=(("100-0", 1.0), ("90-10", 0.9), ("80-20", 0.8),
                     ("70-30", 0.7), ("60-40", 0.6)),
    covariates=("engaged",),
    stage1_model_names=("lapse_noleak_ar", "lapse_noleak_ar_v2",
                        "lapse_noleak", "lapse_noleak_v2"),
)

HUMAN_SPEC = HierarchySpec(
    name="human",
    model_name="lapse_noleak_ar_human",
    levels=("subject", "group"),
    group_labels=("TD", "ASD", "PMS"),
    reference_group="TD",
    unit_col="subject",
    subject_col="subject",
    group_col="group",
    stage_col=None,
    covariates=(),
    stage1_model_names=("lapse_noleak_ar_human", "lapse_noleak_ar_human_v2",
                        "lapse_noleak_human", "lapse_noleak_human_v2"),
)

MOUSE_SPEC = HierarchySpec(
    name="mouse",
    model_name="lapse_noleak_ar_mouse",
    levels=("session", "animal", "group"),
    group_labels=("WT", "SHANK3-HET", "SHANK3-HOM"),
    reference_group="WT",
    unit_col="session_datetime",
    subject_col="animal",
    group_col="group",
    stage_col="stage",
    stage_levels=("100-0", "90-10", "80-20"),
    stage_coding="factor",
    stage_coherence=(("100-0", 1.0), ("90-10", 0.9), ("80-20", 0.8)),
    covariates=(),
    stage1_model_names=("lapse_noleak_ar_mouse", "lapse_noleak_mouse"),
)

_SPECS = {s.name: s for s in (MARMOSET_SPEC, HUMAN_SPEC, MOUSE_SPEC)}
SPEC_NAMES = tuple(_SPECS)


def stage1_model_name(source_dir: str | os.PathLike) -> str:
    """The `model_name` recorded in the stage-1 manifest in `source_dir`; raises if absent."""
    path = os.path.join(os.fspath(source_dir), STAGE1_MANIFEST)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No stage-1 manifest at {path}, so the prior the stage-1 network was trained "
            f"with is unknown. Stage 2 must divide out THAT prior; it will not guess."
        )
    with open(path) as f:
        manifest = json.load(f)
    got = manifest.get("model_name")
    if not got:
        raise ValueError(
            f"{path} records no `model_name`, so the stage-1 training prior is unknown. "
            f"Re-run stage 1 with a version that records it, or add the name to that "
            f"manifest by hand after checking which network produced it."
        )
    return str(got)


def spec_for(name: str, source_dir: str | os.PathLike | None = None) -> HierarchySpec:
    """The spec for species `name`; with `source_dir`, model_name is read from that stage-1 run."""
    if name not in _SPECS:
        raise ValueError(f"Unknown species {name!r}. Options: {list(SPEC_NAMES)}")
    spec = _SPECS[name]
    return spec if source_dir is None else spec.for_stage1(source_dir)


def raw_comparable(a: HierarchySpec, b: HierarchySpec) -> bool:
    """Whether two species' unconstrained priors are on the same scale."""
    return a.prior().same_scale_as(b.prior())


def require_raw_comparable(a: HierarchySpec, b: HierarchySpec) -> None:
    """Raise if two species' unconstrained priors are not on the same scale."""
    if not raw_comparable(a, b):
        pa, pb = a.prior(), b.prior()
        raise ValueError(
            f"Raw cross-species comparison between {a.name!r} and {b.name!r} is invalid: "
            f"their unconstrained priors differ, so the scales are not the same.\n"
            f"  {a.name}: {pa.describe()}\n"
            f"  {b.name}: {pb.describe()}\n"
            f"Use standardised contrasts (Delta / tau) instead."
        )
