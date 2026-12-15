"""Three-level cohort layouts (session -> animal -> group): a fixed AnimalCohortDesign and padded batches."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .design import PAD_GROUP

PAD_ANIMAL = -1
SESSION_SEP = "|"


@dataclass(frozen=True)
class AnimalCohortDesign:
    groups: tuple[str, ...]
    animals: tuple[str, ...]
    animal_group_idx: np.ndarray  # (A,) int, index into `groups`
    sessions: tuple[str, ...]     # "<animal>|<session_datetime>"
    session_animal_idx: np.ndarray  # (S,) int, index into `animals`
    n_trials: np.ndarray          # (S,) int, capped at t_sim
    t_sim: int

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_animals(self) -> int:
        return len(self.animals)

    @property
    def n_sessions(self) -> int:
        return len(self.sessions)

    def group_counts(self) -> dict[str, int]:
        """Animals per group."""
        return {g: int((self.animal_group_idx == i).sum()) for i, g in enumerate(self.groups)}

    def sessions_per_animal(self) -> np.ndarray:
        """(A,) sessions per animal."""
        return np.bincount(self.session_animal_idx, minlength=self.n_animals).astype(np.int64)

    def cap_sessions(self, max_per_animal: int, rng: np.random.Generator) -> "AnimalCohortDesign":
        """Keep a random subset of at most `max_per_animal` sessions per animal, in original order."""
        keep = np.zeros(self.n_sessions, dtype=bool)
        for a in range(self.n_animals):
            idx = np.flatnonzero(self.session_animal_idx == a)
            if idx.size > max_per_animal:
                idx = rng.choice(idx, size=int(max_per_animal), replace=False)
            keep[idx] = True
        return dataclasses.replace(
            self,
            sessions=tuple(s for s, k in zip(self.sessions, keep) if k),
            session_animal_idx=self.session_animal_idx[keep],
            n_trials=self.n_trials[keep],
        )

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("animal_group_idx", "session_animal_idx", "n_trials"):
            d[k] = getattr(self, k).tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "AnimalCohortDesign":
        return cls(
            groups=tuple(d["groups"]),
            animals=tuple(d["animals"]),
            animal_group_idx=np.asarray(d["animal_group_idx"], dtype=np.int64),
            sessions=tuple(d["sessions"]),
            session_animal_idx=np.asarray(d["session_animal_idx"], dtype=np.int64),
            n_trials=np.asarray(d["n_trials"], dtype=np.int64),
            t_sim=int(d["t_sim"]),
        )


def stack_animal_designs(
    designs: Sequence[AnimalCohortDesign],
    a_max: int | None = None,
    s_max: int | None = None,
) -> dict[str, np.ndarray]:
    """Pad per-cohort designs: n_animals (K,), animal_group_idx (K, A) with PAD_GROUP, n_sessions (K,),
    session_animal_idx (K, S) with PAD_ANIMAL, n_trials (K, S) with 0."""
    K = len(designs)
    a_max = max(d.n_animals for d in designs) if a_max is None else int(a_max)
    s_max = max(d.n_sessions for d in designs) if s_max is None else int(s_max)
    out = {"n_animals": np.array([d.n_animals for d in designs], dtype=np.int64),
           "animal_group_idx": np.full((K, a_max), PAD_GROUP, dtype=np.int8),
           "n_sessions": np.array([d.n_sessions for d in designs], dtype=np.int64),
           "session_animal_idx": np.full((K, s_max), PAD_ANIMAL, dtype=np.int16),
           "n_trials": np.zeros((K, s_max), dtype=np.int16)}
    for k, d in enumerate(designs):
        out["animal_group_idx"][k, :d.n_animals] = d.animal_group_idx
        out["session_animal_idx"][k, :d.n_sessions] = d.session_animal_idx
        out["n_trials"][k, :d.n_sessions] = d.n_trials
    return out


def _session_trial_counts(
    csv_path: str, animals: Sequence[str], stage: str, min_trials: int, *,
    specie: str = "Mouse", stage_col: str = "stage_cat",
) -> pd.Series:
    """Trials per (name, session_datetime), filtered as `load_mouse_sessions` / `load_marmoset_sessions`."""
    df = pd.read_csv(
        csv_path,
        compression="infer",
        dtype={"flashes_left": str, "flashes_right": str},
        low_memory=False,
    )
    df = df[(df["specie"] == specie)
            & (df["name"].isin(list(animals)))
            & (df[stage_col] == stage)]
    df = df.dropna(subset=["rt", "choice", "correct_side", "flashes_left", "flashes_right"])
    counts = df.groupby(["name", "session_datetime"]).size()
    return counts[counts >= int(min_trials)]


def animal_design_from_data(
    csv_path: str,
    cohort_csv: str,
    *,
    stage: str = "80-20",
    groups: tuple[str, ...] = ("WT", "SHANK3-HET", "SHANK3-HOM"),
    t_sim: int = 384,
    min_trials: int = 64,
    specie: str = "Mouse",
    stage_col: str = "stage_cat",
    exclude: Sequence[str] = (),
) -> AnimalCohortDesign:
    """Build the design from the trial file (`name`, `specie`, `group`, `stage_col`, `session_datetime`, ...)
    and a cohort roster (`name`, `group`[, `specie`]); animals in `exclude` or without a surviving
    session are dropped."""
    roster = pd.read_csv(cohort_csv, usecols=lambda c: c in ("name", "group", "specie"), low_memory=False)
    if "specie" in roster:
        roster = roster[roster["specie"] == specie].drop(columns="specie")
    roster = roster.drop_duplicates()
    roster = roster[~roster["name"].isin(list(exclude))]
    if roster["name"].duplicated().any():
        raise ValueError("cohort roster assigns an animal to more than one group")
    roster = roster[roster["group"].isin(groups)]
    gi = {g: i for i, g in enumerate(groups)}
    roster = roster.assign(gidx=roster["group"].map(gi)).sort_values(["gidx", "name"])

    counts = _session_trial_counts(csv_path, roster["name"], stage, min_trials, specie=specie, stage_col=stage_col)
    with_sessions = set(counts.index.get_level_values("name"))
    roster = roster[roster["name"].isin(with_sessions)].reset_index(drop=True)
    animals = tuple(roster["name"])
    ai = {a: i for i, a in enumerate(animals)}

    counts = counts.reset_index(name="n")
    counts["aidx"] = counts["name"].map(ai)
    counts = counts.sort_values(["aidx", "session_datetime"]).reset_index(drop=True)
    return AnimalCohortDesign(
        groups=tuple(groups),
        animals=animals,
        animal_group_idx=roster["gidx"].to_numpy(np.int64),
        sessions=tuple(f"{a}{SESSION_SEP}{s}" for a, s in zip(counts["name"], counts["session_datetime"])),
        session_animal_idx=counts["aidx"].to_numpy(np.int64),
        n_trials=np.minimum(counts["n"].to_numpy(np.int64), int(t_sim)),
        t_sim=int(t_sim),
    )


@dataclass(frozen=True)
class AnimalDesignSet:
    """One AnimalCohortDesign per task condition; s_ref / a_ref are fixed embedding reference counts."""
    conditions: tuple[str, ...]
    designs: tuple[AnimalCohortDesign, ...]
    s_ref: int
    a_ref: int

    @classmethod
    def build(cls, designs: dict[str, AnimalCohortDesign]) -> "AnimalDesignSet":
        ds = tuple(designs.values())
        if len({d.groups for d in ds}) != 1 or len({d.t_sim for d in ds}) != 1:
            raise ValueError("condition designs must share groups and t_sim")
        spa = np.concatenate([d.sessions_per_animal() for d in ds])
        return cls(tuple(designs), ds, int(np.median(spa)), int(max(d.n_animals for d in ds)))

    def __getitem__(self, condition: str) -> AnimalCohortDesign:
        return self.designs[self.conditions.index(condition)]

    @property
    def groups(self) -> tuple[str, ...]:
        return self.designs[0].groups

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def t_sim(self) -> int:
        return self.designs[0].t_sim

    def to_dict(self) -> dict:
        return {"conditions": list(self.conditions), "designs": [d.to_dict() for d in self.designs],
                "s_ref": self.s_ref, "a_ref": self.a_ref}

    @classmethod
    def from_dict(cls, d: dict) -> "AnimalDesignSet":
        return cls(tuple(d["conditions"]), tuple(AnimalCohortDesign.from_dict(x) for x in d["designs"]),
                   int(d["s_ref"]), int(d["a_ref"]))
