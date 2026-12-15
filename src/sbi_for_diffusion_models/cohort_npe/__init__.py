"""Single-network hierarchical NPE: the population hierarchy lives in the simulator.

`design` fixes the real cohort layout, `hyperprior` defines the population parameters phi,
`simulate` draws phi -> unit z -> sessions, `network` maps a whole cohort to p(phi | cohort).
"""
from .design import PAD_GROUP, CohortDesign, DesignSampler, design_from_fit_csv, stack_designs, trials_pool_from_fit_csv
from .design_animal import PAD_ANIMAL, AnimalCohortDesign, AnimalDesignSet, animal_design_from_data, stack_animal_designs
from .hyperprior import HYPERPRIOR_PRESETS, CohortHyperprior
from .network import AnimalCohortEmbedding, AnimalCohortNPE, CohortEmbedding, CohortNPE
from .storage import is_packed, pack_x, unpack_x, unpack_x_torch
from .simulate import sample_population, sample_population_animal, simulate_animal_cohorts, simulate_cohorts
