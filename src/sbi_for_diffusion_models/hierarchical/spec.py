"""HierarchySpec: the one place a species' hierarchy is described.

Adding mice later should be a new spec here plus a stage-1 loader, not a rewrite. Group
handling is therefore written as "iterate over `group_labels`", never "WT vs Shank3" —
mice have three genotypes and humans three diagnostic groups.
"""
from __future__ import annotations

from dataclasses import dataclass

from .transforms import UnconstrainedPrior, unconstrained_prior

STAGE_CODINGS = ("factor", "coherence")


@dataclass(frozen=True)
class HierarchySpec:
    """Structure of one species' hierarchical model.

    `levels` is ordered innermost-first: the stage-1 unit comes first, the population last.
    Marmosets are ("session", "animal", "group"); humans do one session each, so the unit
    IS the subject and the model is two-level.
    """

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
    # Numeric pulse reliability per stage, for stage_coding="coherence". Stages absent from
    # this map have no well-defined coherence and must be handled explicitly.
    stage_coherence: tuple[tuple[str, float], ...] = ()
    covariates: tuple[str, ...] = ()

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
    # randomProb is deliberately absent: its pulse reliability varies trial to trial, so it
    # is a factor level with no single coherence value.
    stage_coherence=(("100-0", 1.0), ("90-10", 0.9), ("80-20", 0.8),
                     ("70-30", 0.7), ("60-40", 0.6)),
    covariates=("engaged",),
)

HUMAN_SPEC = HierarchySpec(
    name="human",
    model_name="lapse_noleak_ar_human",
    levels=("subject", "group"),
    group_labels=("TD", "ASD", "PMS"),
    reference_group="TD",
    # One session per subject, so the stage-1 unit and the subject are the same thing.
    unit_col="subject",
    subject_col="subject",
    group_col="group",
    stage_col=None,
    covariates=(),
)

# Not in scope yet (HIERARCHICAL_PLAN.md), but declared so the structural assumption is
# recorded: mice are the marmoset model with three genotypes. Their prior is RETUNED, so
# raw cross-species contrasts against marmoset/human are invalid — see `raw_comparable`.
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
)

_SPECS = {s.name: s for s in (MARMOSET_SPEC, HUMAN_SPEC, MOUSE_SPEC)}
SPEC_NAMES = tuple(_SPECS)


def spec_for(name: str) -> HierarchySpec:
    if name not in _SPECS:
        raise ValueError(f"Unknown species {name!r}. Options: {list(SPEC_NAMES)}")
    return _SPECS[name]


def raw_comparable(a: HierarchySpec, b: HierarchySpec) -> bool:
    """Whether two species' unconstrained parameters live on the same scale.

    True for marmoset vs human (both use `build_prior_theta_lapse_noleak_ar`). False for
    anything vs mouse, whose priors are retuned — only standardised contrasts
    (`Delta / tau`) transfer in that case.
    """
    return a.prior().same_scale_as(b.prior())


def require_raw_comparable(a: HierarchySpec, b: HierarchySpec) -> None:
    """Guard for raw cross-species contrasts. Fails loudly rather than reporting nonsense."""
    if not raw_comparable(a, b):
        pa, pb = a.prior(), b.prior()
        raise ValueError(
            f"Raw cross-species comparison between {a.name!r} and {b.name!r} is invalid: "
            f"their unconstrained priors differ, so the scales are not the same.\n"
            f"  {a.name}: {pa.describe()}\n"
            f"  {b.name}: {pb.describe()}\n"
            f"Use standardised contrasts (Delta / tau) instead."
        )
