"""Two-stage hierarchical model over amortized NPE posteriors.

Stage 1 (`stage1`) summarises each unit's NPE posterior in unconstrained space and divides
out the NPE training prior. Stage 2 (not yet implemented) fits the multilevel model to
those summaries. `spec` describes each species' hierarchy; `transforms` handles the
unconstrained-space bijections and prior extraction.

See HIERARCHICAL_PLAN.md for the derivation, the measured feasibility results, and the
task breakdown.
"""
from .contrasts import (
    alignment,
    animal_estimates,
    covariate_effects,
    group_mean_contrasts,
    group_means_natural,
    per_stage_contrasts,
    shrinkage_estimates,
    variability_contrasts,
)
from .io import (
    Design,
    group_counts,
    load_human_units,
    load_marmoset_session_units,
    session_dirname,
    units_to_arrays,
    units_to_design,
)
from .model import (
    model_hyperparams,
    sum_to_zero_basis,
    three_level_model,
    two_level_model,
)
from .spec import (
    HUMAN_SPEC,
    MARMOSET_SPEC,
    MOUSE_SPEC,
    SPEC_NAMES,
    HierarchySpec,
    raw_comparable,
    require_raw_comparable,
    spec_for,
)
from .stage1 import (
    DIVIDE_MODES,
    EPS_FRAC,
    ROBUST_DEFAULT,
    UnitStats,
    divide_prior,
    divide_summary,
    gaussian_summary,
    max_division_fraction,
    stage1_arrays,
    stage1_table,
    unit_stats,
)
from .transforms import (
    UnconstrainedPrior,
    prior_logpdf,
    to_constrained,
    to_unconstrained,
    unconstrained_prior,
)

__all__ = [
    "HierarchySpec", "MARMOSET_SPEC", "HUMAN_SPEC", "MOUSE_SPEC", "SPEC_NAMES",
    "spec_for", "raw_comparable", "require_raw_comparable",
    "UnconstrainedPrior", "unconstrained_prior", "to_unconstrained", "to_constrained",
    "prior_logpdf",
    "UnitStats", "unit_stats", "gaussian_summary", "divide_prior",
    "max_division_fraction", "stage1_table", "stage1_arrays", "divide_summary",
    "DIVIDE_MODES", "EPS_FRAC", "ROBUST_DEFAULT",
    "two_level_model", "three_level_model", "model_hyperparams", "sum_to_zero_basis",
    "load_human_units", "load_marmoset_session_units", "session_dirname",
    "units_to_arrays", "units_to_design", "Design", "group_counts",
    "group_mean_contrasts", "variability_contrasts", "group_means_natural",
    "per_stage_contrasts", "covariate_effects", "animal_estimates",
    "shrinkage_estimates", "alignment",
]
