"""Cohort layouts: a fixed CohortDesign, a DesignSampler drawing one per cohort, and padded batches."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

PAD_GROUP = -1


@dataclass(frozen=True)
class CohortDesign:
    subjects: tuple[str, ...]
    groups: tuple[str, ...]
    group_idx: np.ndarray  # (N,) int, index into `groups`
    n_trials: np.ndarray   # (N,) int, capped at t_sim
    t_sim: int

    @property
    def n_units(self) -> int:
        return len(self.subjects)

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    def group_counts(self) -> dict[str, int]:
        return {g: int((self.group_idx == i).sum()) for i, g in enumerate(self.groups)}

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["group_idx"] = self.group_idx.tolist()
        d["n_trials"] = self.n_trials.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CohortDesign":
        return cls(
            subjects=tuple(d["subjects"]),
            groups=tuple(d["groups"]),
            group_idx=np.asarray(d["group_idx"], dtype=np.int64),
            n_trials=np.asarray(d["n_trials"], dtype=np.int64),
            t_sim=int(d["t_sim"]),
        )


@dataclass(frozen=True)
class DesignSampler:
    """Draws a CohortDesign per cohort: group sizes uniform on [lo, hi], trial counts from a pool."""
    groups: tuple[str, ...]
    n_range: tuple[tuple[int, int], ...]
    trials_pool: tuple[int, ...]
    t_sim: int

    def __post_init__(self) -> None:
        if len(self.n_range) != len(self.groups):
            raise ValueError("one (lo, hi) per group")
        for g, (lo, hi) in zip(self.groups, self.n_range):
            if lo < 1 or hi < lo:
                raise ValueError(f"{g}: need 1 <= lo <= hi, got {(lo, hi)}")
        if min(self.trials_pool) < 1 or max(self.trials_pool) > self.t_sim:
            raise ValueError("trials_pool must lie in [1, t_sim]")

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_max(self) -> int:
        return sum(hi for _, hi in self.n_range)

    @property
    def n_ref(self) -> int:
        return sum((lo + hi) // 2 for lo, hi in self.n_range)

    def sample(self, rng: np.random.Generator) -> CohortDesign:
        sizes = [int(rng.integers(lo, hi + 1)) for lo, hi in self.n_range]
        group_idx = np.repeat(np.arange(self.n_groups), sizes)
        n_trials = rng.choice(np.asarray(self.trials_pool), size=int(group_idx.size))
        subjects = tuple(f"{self.groups[g]}_{j}" for g, n in enumerate(sizes) for j in range(n))
        return CohortDesign(subjects, self.groups, group_idx.astype(np.int64),
                            n_trials.astype(np.int64), self.t_sim)

    def contains(self, design: CohortDesign) -> dict[str, tuple[int, int, int]]:
        """Groups whose size in `design` falls outside the training range: {group: (n, lo, hi)}."""
        counts = design.group_counts()
        return {g: (counts.get(g, 0), lo, hi) for g, (lo, hi) in zip(self.groups, self.n_range)
                if not lo <= counts.get(g, 0) <= hi}

    def to_dict(self) -> dict:
        return {"groups": list(self.groups), "n_range": [list(r) for r in self.n_range],
                "trials_pool": list(self.trials_pool), "t_sim": self.t_sim}

    @classmethod
    def from_dict(cls, d: dict) -> "DesignSampler":
        return cls(tuple(d["groups"]), tuple(tuple(int(v) for v in r) for r in d["n_range"]),
                   tuple(int(v) for v in d["trials_pool"]), int(d["t_sim"]))


def stack_designs(designs: Sequence[CohortDesign], n_max: int | None = None) -> dict[str, np.ndarray]:
    """Pad per-cohort designs to a common N: n_units (K,), group_idx (K, N) with PAD_GROUP, n_trials (K, N) with 0."""
    K = len(designs)
    n_max = max(d.n_units for d in designs) if n_max is None else int(n_max)
    out = {"n_units": np.array([d.n_units for d in designs], dtype=np.int64),
           "group_idx": np.full((K, n_max), PAD_GROUP, dtype=np.int8),
           "n_trials": np.zeros((K, n_max), dtype=np.int16)}
    for k, d in enumerate(designs):
        out["group_idx"][k, :d.n_units] = d.group_idx
        out["n_trials"][k, :d.n_units] = d.n_trials
    return out


def design_from_fit_csv(
    path: str,
    *,
    groups: tuple[str, ...] = ("ASD", "TD", "PMS"),
    t_sim: int = 256,
) -> CohortDesign:
    """Build the design from a stage-1 `all_subjects.csv` (subject, group, n_trials)."""
    df = pd.read_csv(path)
    df = df[df["group"].isin(groups)].sort_values(["group", "subject"]).reset_index(drop=True)
    gi = {g: i for i, g in enumerate(groups)}
    return CohortDesign(
        subjects=tuple(df["subject"]),
        groups=tuple(groups),
        group_idx=df["group"].map(gi).to_numpy(np.int64),
        n_trials=np.minimum(df["n_trials"].to_numpy(np.int64), int(t_sim)),
        t_sim=int(t_sim),
    )


def trials_pool_from_fit_csv(path: str, *, groups: tuple[str, ...], t_sim: int) -> tuple[int, ...]:
    df = pd.read_csv(path)
    n = df.loc[df["group"].isin(groups), "n_trials"].to_numpy(np.int64)
    return tuple(int(v) for v in np.minimum(n, int(t_sim)))
