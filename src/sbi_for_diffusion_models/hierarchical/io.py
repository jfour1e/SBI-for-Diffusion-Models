"""Load saved NPE posteriors into stage-1 `UnitStats`, per species.

Humans are complete already: `scripts/fit_all_humans.py` wrote one posterior per subject.
Marmosets get one posterior per SESSION from `scripts/fit_marmoset_sessions.py` (Task 4 of
HIERARCHICAL_PLAN.md); `load_marmoset_session_units` reads those the same way
`load_human_units` reads the human ones, so both species enter stage 2 identically.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .spec import HierarchySpec
from .stage1 import EPS_FRAC, ROBUST_DEFAULT, UnitStats, unit_stats

_WS = re.compile(r"\s+")


def _resolve_prior(spec: HierarchySpec, drop_params):
    """(prior, column indices) after optionally dropping dimensions.

    `drop_params` powers the 6-dimensional sensitivity arm of HIERARCHICAL_PLAN.md
    (dropping `p_lapse`, which the marmoset data barely constrain). The drop happens on the
    POSTERIOR SAMPLES, before the Gaussian summary and the prior division, so what is fitted
    is the honest marginal in the remaining dimensions.
    """
    prior = spec.prior()
    drop = tuple(drop_params or ())
    if not drop:
        return prior, None
    keep = tuple(p for p in prior.param_names if p not in drop)
    unknown = [p for p in drop if p not in prior.param_names]
    if unknown:
        raise ValueError(f"drop_params names unknown parameters {unknown}")
    return prior.subset(keep), prior.subset_indices(keep)


def session_dirname(session_datetime: str) -> str:
    """Directory name for one session's posterior.

    A handful of marmoset `session_datetime` keys carry runs of internal whitespace
    (e.g. `20-Dec-2023-   09-32-59`), so the raw key is not a pleasant directory name.
    Whitespace runs collapse to a single `_`; everything else is left alone so the mapping
    stays obvious. Writer and reader must both go through this function.
    """
    return _WS.sub("_", str(session_datetime).strip())


def load_human_units(
    outdir: str,
    spec: HierarchySpec,
    *,
    mode: str = "adaptive",
    robust: bool = ROBUST_DEFAULT,
    eps_frac: float = EPS_FRAC,
    subjects_csv: str = "all_subjects.csv",
    require_groups: bool = True,
    drop_params: tuple[str, ...] = (),
) -> list[UnitStats]:
    """Read `group_outputs_humans/` into one UnitStats per subject.

    Expects `<outdir>/<subjects_csv>` for the group labels and
    `<outdir>/subjects/<id>/posterior.npy` for the samples. Every subject in the CSV must
    have a posterior file — a missing one is an error, not a silent skip, because dropping
    subjects would quietly change the group n.
    """
    prior, keep_idx = _resolve_prior(spec, drop_params)
    csv_path = os.path.join(outdir, subjects_csv)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"missing subject table: {csv_path}")
    df = pd.read_csv(csv_path)

    for col in ("subject", "group"):
        if col not in df.columns:
            raise ValueError(f"{csv_path} lacks required column {col!r}")
    if require_groups:
        unknown = set(df["group"]) - set(spec.group_labels)
        if unknown:
            raise ValueError(
                f"{csv_path} has groups {sorted(unknown)} not in the "
                f"{spec.name} spec's {spec.group_labels}"
            )

    units, missing = [], []
    for r in df.itertuples():
        f = os.path.join(outdir, "subjects", str(r.subject), "posterior.npy")
        if not os.path.exists(f):
            missing.append(str(r.subject))
            continue
        theta = np.load(f)
        if keep_idx is not None:
            theta = theta[:, keep_idx]
        meta = dict(subject=str(r.subject), group=str(r.group))
        if "n_trials" in df.columns:
            meta["n_trials"] = int(getattr(r, "n_trials"))
        units.append(
            unit_stats(theta, prior, unit=str(r.subject), mode=mode,
                       robust=robust, eps_frac=eps_frac, meta=meta)
        )
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} subjects in {csv_path} have no posterior.npy "
            f"(first few: {missing[:5]})"
        )
    return units


def load_marmoset_session_units(
    outdir: str,
    spec: HierarchySpec,
    *,
    mode: str = "adaptive",
    robust: bool = ROBUST_DEFAULT,
    eps_frac: float = EPS_FRAC,
    sessions_csv: str = "all_sessions.csv",
    require_groups: bool = True,
    min_trials: int = 0,
    drop_params: tuple[str, ...] = (),
) -> list[UnitStats]:
    """Read `group_outputs_sessions/` into one UnitStats per marmoset SESSION.

    Mirrors `load_human_units`. Expects `<outdir>/<sessions_csv>` for the identifiers and
    `<outdir>/animals/<animal>/<stage>/<session_dirname>/posterior.npy` for the samples.
    Every row of the CSV must have a posterior file — a missing one is an error, not a
    silent skip, because dropping sessions would quietly change the design.

    `min_trials` exists only for the sensitivity arms of HIERARCHICAL_PLAN.md (floors of
    0 / 20 / 50). The default is 0: stage 1 deliberately fits every session and lets the
    hierarchy down-weight the short ones through a wide `S_tilde`, rather than deleting
    real information. Each unit's meta carries `n_trials` so the floor can be applied here
    instead of being baked into the fits.

    meta per unit: animal, group, stage, session_datetime, engaged, n_trials, accuracy.
    """
    prior, keep_idx = _resolve_prior(spec, drop_params)
    csv_path = os.path.join(outdir, sessions_csv)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"missing session table: {csv_path}")
    df = pd.read_csv(csv_path)

    required = ("animal", "group", "stage", "session_datetime", "n_trials")
    for col in required:
        if col not in df.columns:
            raise ValueError(f"{csv_path} lacks required column {col!r}")
    if require_groups:
        unknown = set(df["group"].astype(str)) - set(spec.group_labels)
        if unknown:
            raise ValueError(
                f"{csv_path} has groups {sorted(unknown)} not in the "
                f"{spec.name} spec's {spec.group_labels}"
            )
    if spec.stage_levels:
        unknown_stages = set(df["stage"].astype(str)) - set(spec.stage_levels)
        if unknown_stages:
            raise ValueError(
                f"{csv_path} has stages {sorted(unknown_stages)} not in the "
                f"{spec.name} spec's {spec.stage_levels}"
            )

    if min_trials > 0:
        df = df[df["n_trials"].astype(int) >= int(min_trials)].copy()
        if df.empty:
            raise ValueError(f"no session in {csv_path} has >= {min_trials} trials")

    units, missing = [], []
    for r in df.itertuples():
        sess = str(getattr(r, "session_datetime"))
        f = os.path.join(outdir, "animals", str(r.animal), str(r.stage),
                         session_dirname(sess), "posterior.npy")
        if not os.path.exists(f):
            missing.append(f)
            continue
        theta = np.load(f)
        if keep_idx is not None:
            theta = theta[:, keep_idx]
        meta = dict(
            animal=str(r.animal),
            group=str(r.group),
            stage=str(r.stage),
            session_datetime=sess,
            n_trials=int(getattr(r, "n_trials")),
        )
        if "engaged" in df.columns:
            meta["engaged"] = bool(getattr(r, "engaged"))
        if "accuracy" in df.columns:
            meta["accuracy"] = float(getattr(r, "accuracy"))
        units.append(
            unit_stats(
                theta, prior,
                unit=f"{r.animal}/{r.stage}/{sess}",
                mode=mode, robust=robust, eps_frac=eps_frac, meta=meta,
            )
        )
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} sessions in {csv_path} have no posterior.npy "
            f"(first few: {missing[:5]})"
        )
    return units


def units_to_arrays(
    units: list[UnitStats], spec: HierarchySpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Stack units into stage-2 inputs.

    Returns (m_obs (N,D), S_obs (N,D,D), group_idx (N,), group_labels_present).
    Group indices follow the spec's `group_labels` order, with the reference group first in
    the contrast machinery — so index order is stable across runs and species.
    """
    labels = [g for g in spec.group_labels
              if any(u.meta.get("group") == g for u in units)]
    if not labels:
        raise ValueError(
            f"no unit carries a group in {spec.group_labels}; check the stage-1 metadata"
        )
    idx_of = {g: i for i, g in enumerate(labels)}

    m_obs = np.stack([u.m_tilde for u in units])
    S_obs = np.stack([u.S_tilde for u in units])
    try:
        group_idx = np.array([idx_of[u.meta["group"]] for u in units], dtype=np.int32)
    except KeyError as e:
        raise ValueError(f"a unit has group {e} which is not in {labels}") from None
    return m_obs, S_obs, group_idx, labels


@dataclass(frozen=True)
class Design:
    """Everything the three-level model indexes on, built once from the stage-1 units.

    The index vectors are the single most dangerous thing in this analysis to get wrong —
    a misaligned `animal_idx` or `stage_idx` silently produces a plausible-looking but
    meaningless contrast. So they are built HERE, from each unit's own metadata, and
    `check()` re-derives them independently and asserts they agree.
    """

    m_obs: np.ndarray                 # (N, D)
    S_obs: np.ndarray                 # (N, D, D)
    animal_idx: np.ndarray            # (N,) session -> animal
    animal_group_idx: np.ndarray      # (A,) animal -> group
    stage_idx: np.ndarray             # (N,) session -> stage
    X: np.ndarray | None              # (N, K) session covariates
    group_labels: list[str]
    animal_labels: list[str]
    stage_labels: list[str]
    covariate_names: list[str]
    unit_names: list[str] = field(default_factory=list)

    @property
    def n_sessions(self) -> int:
        return int(self.m_obs.shape[0])

    @property
    def n_animals(self) -> int:
        return len(self.animal_labels)

    @property
    def n_groups(self) -> int:
        return len(self.group_labels)

    @property
    def n_stages(self) -> int:
        return len(self.stage_labels)

    @property
    def session_group_idx(self) -> np.ndarray:
        return self.animal_group_idx[self.animal_idx]

    def reference_index(self, reference_group: str) -> int:
        if reference_group not in self.group_labels:
            raise ValueError(
                f"reference group {reference_group!r} absent from {self.group_labels}"
            )
        return self.group_labels.index(reference_group)

    def cell_counts(self) -> pd.DataFrame:
        """Sessions per (group, stage) and per (animal, stage) — the design, made visible."""
        return pd.DataFrame(dict(
            animal=[self.animal_labels[a] for a in self.animal_idx],
            group=[self.group_labels[g] for g in self.session_group_idx],
            stage=[self.stage_labels[s] for s in self.stage_idx],
        ))

    def check(self, units: list[UnitStats]) -> None:
        """Independently re-derive the indices from `units` and assert they match.

        Cheap, and it is the check that stands between an indexing bug and a wrong grant
        claim. Also verifies every animal maps to exactly one group.
        """
        if len(units) != self.n_sessions:
            raise AssertionError(f"{len(units)} units but {self.n_sessions} rows")
        for i, u in enumerate(units):
            if self.animal_labels[self.animal_idx[i]] != str(u.meta["animal"]):
                raise AssertionError(f"animal_idx mismatch at row {i}: {u.unit}")
            if self.stage_labels[self.stage_idx[i]] != str(u.meta["stage"]):
                raise AssertionError(f"stage_idx mismatch at row {i}: {u.unit}")
            g = self.group_labels[self.animal_group_idx[self.animal_idx[i]]]
            if g != str(u.meta["group"]):
                raise AssertionError(f"group mismatch at row {i}: {u.unit}")
            if not np.allclose(self.m_obs[i], u.m_tilde):
                raise AssertionError(f"m_tilde mismatch at row {i}: {u.unit}")
        seen: dict[str, str] = {}
        for u in units:
            a, g = str(u.meta["animal"]), str(u.meta["group"])
            if seen.setdefault(a, g) != g:
                raise AssertionError(f"animal {a} appears in two groups: {seen[a]} and {g}")


def units_to_design(
    units: list[UnitStats], spec: HierarchySpec, *, covariates: tuple[str, ...] | None = None
) -> Design:
    """Stack units into the three-level model's inputs.

    Group order follows the spec (so the reference group's index is stable across runs);
    stage order follows `spec.stage_levels`; animals are sorted by name. Levels that no unit
    uses are dropped, so a sensitivity arm that filters sessions cannot end up with an empty
    stage that the sum-to-zero constraint would then be defined over.
    """
    if not spec.has_subject_level:
        raise ValueError(
            f"{spec.name} has no subject level above the unit; use units_to_arrays"
        )
    cov_names = list(spec.covariates if covariates is None else covariates)

    group_labels = [g for g in spec.group_labels
                    if any(str(u.meta.get("group")) == g for u in units)]
    if not group_labels:
        raise ValueError("no unit carries a known group; check the stage-1 metadata")
    stage_labels = [s for s in spec.stage_levels
                    if any(str(u.meta.get("stage")) == s for u in units)]
    if not stage_labels:
        raise ValueError("no unit carries a known stage; check the stage-1 metadata")
    animal_labels = sorted({str(u.meta["animal"]) for u in units})

    g_of = {g: i for i, g in enumerate(group_labels)}
    s_of = {s: i for i, s in enumerate(stage_labels)}
    a_of = {a: i for i, a in enumerate(animal_labels)}

    animal_group_idx = np.full(len(animal_labels), -1, dtype=np.int32)
    for u in units:
        a, g = a_of[str(u.meta["animal"])], g_of[str(u.meta["group"])]
        if animal_group_idx[a] not in (-1, g):
            raise ValueError(f"animal {u.meta['animal']} appears in more than one group")
        animal_group_idx[a] = g

    X = None
    if cov_names:
        cols = []
        for name in cov_names:
            vals = []
            for u in units:
                if name not in u.meta:
                    raise ValueError(f"unit {u.unit} lacks covariate {name!r}")
                vals.append(float(bool(u.meta[name])) if isinstance(u.meta[name], (bool, np.bool_))
                            else float(u.meta[name]))
            cols.append(vals)
        X = np.asarray(cols, dtype=np.float64).T          # (N, K)

    design = Design(
        m_obs=np.stack([u.m_tilde for u in units]),
        S_obs=np.stack([u.S_tilde for u in units]),
        animal_idx=np.array([a_of[str(u.meta["animal"])] for u in units], dtype=np.int32),
        animal_group_idx=animal_group_idx,
        stage_idx=np.array([s_of[str(u.meta["stage"])] for u in units], dtype=np.int32),
        X=X,
        group_labels=group_labels,
        animal_labels=animal_labels,
        stage_labels=stage_labels,
        covariate_names=cov_names,
        unit_names=[u.unit for u in units],
    )
    design.check(units)
    return design


def group_counts(units: list[UnitStats]) -> dict[str, int]:
    out: dict[str, int] = {}
    for u in units:
        g = str(u.meta.get("group", "?"))
        out[g] = out.get(g, 0) + 1
    return out
