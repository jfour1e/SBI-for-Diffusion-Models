#!/usr/bin/env python
"""Posterior-predictive simulation for a cohort NPE real fit (one array task = R replicates).

Every unit of the fit (human subject / animal session) is re-run trial by trial on its own presented
stimulus: the recorded flashes, continued past the end of the recorded string from the trial's
generative rule (human: the trial's probflashright / probflashleft pair; mouse: one flash per bin,
toward the correct side with the corpus p_success; marmoset strings already span T_MAX). Trial
count, correct side and visit boundaries are the observed ones; the history term is driven by the
model's own simulated choices. Timeouts are retried MAX_TIMEOUT_TRIES times (fresh noise and fresh
continuation), then set to T_MAX with a random choice, as in the training simulator.

MODE=unit        theta_i ~ p(z_i | cohort) from posterior_units_real.npz (draws independent across units)
MODE=population  phi ~ p(phi | cohort) from posterior_real.npz, then a fresh z for every unit position

Env:
  SPECIES       human | marmoset | mouse; must match the fit (sets T_MAX / PULSE_INTERVAL)
  FIT_DIR       real-fit directory, e.g. cohort_npe_runs/ens_marm3_all49/real_70-30
  MODE          unit (default) | population
  R             replicates per task (default 25)
  SEED          base seed (default 0)
  SGE_TASK_ID   task index, 1-based (TASK overrides)
  OUT_DIR       default FIT_DIR/ppc_<MODE>
  CHECK         1: compare the rebuilt observed trials with the fit's loaders, then exit

Writes OUT_DIR/observed.npz (identical in every task) and OUT_DIR/sim_<task>.npz.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

torch.distributions.Distribution.set_default_validate_args(False)

sys.path.insert(0, os.path.dirname(__file__))

from sbi_for_diffusion_models.cohort_npe import (  # noqa: E402
    AnimalCohortDesign, CohortDesign, CohortHyperprior, sample_population, sample_population_animal,
)
from sbi_for_diffusion_models.cohort_npe.design_animal import SESSION_SEP  # noqa: E402
from sbi_for_diffusion_models.hierarchical.transforms import to_constrained  # noqa: E402
from sbi_for_diffusion_models.load_human import derive_stage_cat  # noqa: E402
from sbi_for_diffusion_models.model_specs import select_model  # noqa: E402
from sbi_for_diffusion_models.models.rt_choice_model import max_num_pulses  # noqa: E402
from sbi_for_diffusion_models.provenance import file_provenance  # noqa: E402
from sbi_for_diffusion_models.run_config import (  # noqa: E402
    MAX_TIMEOUT_TRIES, PULSE_INTERVAL, RUN_CONFIG_PARAMS, SPECIES, T_MAX,
)

cfg = RUN_CONFIG_PARAMS
P = max_num_pulses()
REQUIRED = ["rt", "choice", "correct_side", "flashes_left", "flashes_right"]


def species_of(model_name: str) -> str:
    return "human" if "_human" in model_name else "mouse" if "_mouse" in model_name else "marmoset"


def fit_meta(fit_dir: str) -> tuple[dict, dict, dict]:
    """-> (manifest, design dict, corpus meta of the first ensemble member)."""
    with open(os.path.join(fit_dir, "manifest.json")) as f:
        manifest = json.load(f)
    with open(os.path.join(fit_dir, "design.json")) as f:
        design = json.load(f)
    ck = torch.load(os.path.join(manifest["run_dirs"][0], "best.pt"), map_location="cpu", weights_only=False)
    return manifest, design, ck["meta"]


# ---- observed trials, in the order the fit's loaders produce them ----

def _bits(s: pd.Series) -> np.ndarray:
    s = s.fillna("").astype(str).str.ljust(P, "0").str.slice(0, P)
    return np.frombuffer("".join(s.tolist()).encode("ascii"), dtype=np.uint8).reshape(-1, P) == ord("1")


def encode_pulses(df: pd.DataFrame, species: str) -> np.ndarray:
    L, R = _bits(df.flashes_left), _bits(df.flashes_right)
    if species == "human":
        return R.astype(np.float32) - L.astype(np.float32)
    s = np.zeros(L.shape, dtype=np.float32)
    if species == "marmoset":
        s[R & ~L] = 1.0
        s[L] = -1.0
    else:
        s[R & ~L] = 1.0
        s[L & ~R] = -1.0
    return s


def human_frames(data_path: str, subjects: list[str]) -> list[pd.DataFrame]:
    df = pd.read_csv(data_path, compression="infer", dtype={"flashes_left": str, "flashes_right": str},
                     low_memory=False)
    df = df[df.specie == "Human"]
    out = []
    for subj in subjects:
        d = df[df.name == subj]
        if "session_id" in d.columns:
            order = d.groupby("session_id", sort=False)["session_datetime"].min().sort_values(kind="mergesort").index
            parts = [d[d.session_id == s] for s in order]
        else:
            parts = [d]
        cleaned = []
        for part in parts:
            part = part.sort_values("trial", kind="mergesort", na_position="last").reset_index(drop=True)
            if "stage_cat" not in part.columns or part.stage_cat.isna().all():
                part["stage_cat"] = derive_stage_cat(part)
            part = part[(part.stage_cat == "test") & (part.outcome != "omission")].dropna(subset=REQUIRED)
            part = part.reset_index(drop=True)
            cleaned.append(part.assign(session_start=np.arange(len(part)) == 0))
        out.append(pd.concat(cleaned, ignore_index=True))
    return out


def animal_frames(data_path: str, species: str, stage: str, sessions: list[str]) -> list[pd.DataFrame]:
    df = pd.read_csv(data_path, compression="infer", dtype={"flashes_left": str, "flashes_right": str},
                     low_memory=False)
    if species == "mouse":
        df = df[(df.specie == "Mouse") & (df.stage_cat == stage)].dropna(subset=REQUIRED)
    else:
        df = df[df.stage == stage]
    animals = {sid.split(SESSION_SEP, 1)[0] for sid in sessions}
    by_sid = {}
    for (animal, sess_dt), g in df[df.name.isin(animals)].groupby(["name", "session_datetime"]):
        if species == "mouse":
            g = g.sort_values("trial_datetime" if "trial_datetime" in g.columns else "trial")
        by_sid[f"{animal}{SESSION_SEP}{sess_dt}"] = g.reset_index(drop=True)
    return [by_sid[sid].assign(session_start=np.arange(len(by_sid[sid])) == 0) for sid in sessions]


class Observed:
    """Flat trial arrays over all units (unit i owns rows offset[i] : offset[i] + n[i])."""

    def __init__(self, species: str, frames: list[pd.DataFrame], n_trials: np.ndarray, p_success: float | None):
        for i, (f, n) in enumerate(zip(frames, n_trials)):
            if len(f) < n:
                raise SystemExit(f"unit {i}: {len(f)} trials in the data, design expects {n}")
        df = pd.concat([f.iloc[:n] for f, n in zip(frames, n_trials)], ignore_index=True)
        self.species = species
        self.n = np.asarray(n_trials, dtype=np.int64)
        self.offset = np.concatenate([[0], np.cumsum(self.n)[:-1]])
        self.rt = df.rt.to_numpy(float)
        self.choice_right = (df.choice.to_numpy() == "right")
        self.correct_right = (df.correct_side.to_numpy() == "right")
        self.session_start = df.session_start.to_numpy(bool)
        self.pulses = encode_pulses(df, species)
        lens = np.minimum(df.flashes_left.fillna("").str.len(), df.flashes_right.fillna("").str.len())
        self.n_shown = np.minimum(lens.to_numpy(), P).astype(np.int64)
        sign = np.where(self.correct_right, 1.0, -1.0)
        if species == "human":
            self.p_right = df.probflashright.to_numpy(float)
            self.p_left = df.probflashleft.to_numpy(float)
            self.cond = self.p_right
        elif species == "mouse":
            self.p_correct = float(p_success)
            self.cond = np.full(len(df), float(p_success))
        else:
            if (self.n_shown < P).any():
                raise SystemExit(f"{int((self.n_shown < P).sum())} marmoset trials have flash strings shorter than P={P}")
            self.cond = (self.pulses * sign[:, None] > 0).mean(1)

    def stimulus(self, rows: np.ndarray, gen: torch.Generator) -> torch.Tensor:
        """rows (B,) flat trial indices -> (B, P) pulses: recorded flashes, generated past the string."""
        s = torch.from_numpy(self.pulses[rows])
        if self.species == "marmoset":
            return s
        B = len(rows)
        tail = torch.arange(P)[None, :] >= torch.from_numpy(self.n_shown[rows])[:, None]
        if self.species == "human":
            pr = torch.from_numpy(self.p_right[rows]).float()[:, None]
            pl = torch.from_numpy(self.p_left[rows]).float()[:, None]
            cont = ((torch.rand((B, P), generator=gen) < pr).float()
                    - (torch.rand((B, P), generator=gen) < pl).float())
        else:
            sign = torch.from_numpy(np.where(self.correct_right[rows], 1.0, -1.0)).float()[:, None]
            cont = torch.where(torch.rand((B, P), generator=gen) < self.p_correct, sign, -sign)
        return torch.where(tail, cont, s)

    def save(self, path: str, **extra) -> None:
        tmp = path + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, n=self.n, offset=self.offset, rt=self.rt, choice_right=self.choice_right,
                            correct_right=self.correct_right, session_start=self.session_start,
                            n_shown=self.n_shown, cond=self.cond, **extra)
        os.replace(tmp, path)


def check_against_loaders(obs: Observed, design, data_path: str, species: str, meta: dict, stage: str | None) -> None:
    """Rebuild the fit's observed cohort with its own loaders and compare every feature."""
    from cohort_npe_fit_real import observed_animal_cohort, observed_cohort
    if species == "human":
        x = observed_cohort(design, data_path)[0]
    elif species == "mouse":
        x = observed_animal_cohort(design, data_path, meta["stage"])[0]
    else:
        x = observed_animal_cohort(design, data_path, stage, int(meta["min_trials"]))[0]
    prev_c = np.zeros_like(obs.rt)
    prev_o = np.zeros_like(obs.rt)
    sgn_c = np.where(obs.choice_right, 1.0, -1.0)
    sgn_o = np.where(obs.choice_right == obs.correct_right, 1.0, -1.0)
    prev_c[1:], prev_o[1:] = sgn_c[:-1], sgn_o[:-1]
    prev_c[obs.session_start] = 0.0
    prev_o[obs.session_start] = 0.0
    k = np.arange(P)[None, :]
    perceived = k < np.minimum(np.floor(obs.rt / float(PULSE_INTERVAL)), obs.n_shown)[:, None]
    mine = np.concatenate([np.log(np.maximum(obs.rt, 1e-6))[:, None], obs.choice_right[:, None],
                           prev_c[:, None], prev_o[:, None], np.where(perceived, obs.pulses, 0.0)], 1)
    theirs = np.concatenate([x[i, :n] for i, n in enumerate(obs.n)])
    bad = ~np.isclose(mine, theirs, atol=1e-5)
    print(f"CHECK {mine.shape[0]} trials x {mine.shape[1]} features: {int(bad.any(1).sum())} trials differ "
          f"(by feature: log_rt {bad[:, 0].sum()}, choice {bad[:, 1].sum()}, prev {bad[:, 2:4].sum()}, "
          f"pulses {bad[:, 4:].sum()})", flush=True)
    if bad.any():
        raise SystemExit("observed trials do not match the fit")


# ---- parameters ----

def unit_theta(fit_dir: str, kinds, n_units: int, R: int, task: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(os.path.join(fit_dir, "posterior_units_real.npz"))["z"]          # (n_post, N, D)
    if z.shape[1] != n_units:
        raise SystemExit(f"posterior_units_real.npz has {z.shape[1]} units, design has {n_units}")
    cols = slice((task - 1) * R, task * R)
    if cols.stop > z.shape[0]:
        raise SystemExit(f"task {task} x R={R} exceeds the {z.shape[0]} unit draws")
    perm = np.argsort(np.random.default_rng(seed).random((n_units, z.shape[0])), axis=1)[:, cols]   # (N, R)
    zz = z[perm.T, np.arange(n_units)[None, :]]                                  # (R, N, D)
    return to_constrained(zz.reshape(-1, zz.shape[-1]), kinds).reshape(zz.shape), perm.T


def population_theta(fit_dir: str, hp: CohortHyperprior, design, animal: bool, R: int, task: int,
                     seed: int) -> tuple[np.ndarray, np.ndarray]:
    phi = np.load(os.path.join(fit_dir, "posterior_real.npz"))["post"]
    idx = np.random.default_rng(seed).permutation(len(phi))[(task - 1) * R: task * R]
    if len(idx) < R:
        raise SystemExit(f"task {task} x R={R} exceeds the {len(phi)} phi draws")
    rng = np.random.default_rng([seed, task])
    if animal:
        _, _, z = sample_population_animal(
            hp, np.repeat(np.asarray(design.animal_group_idx)[None], R, 0),
            np.repeat(np.asarray(design.session_animal_idx)[None], R, 0), rng, phi=phi[idx])
    else:
        _, z = sample_population(hp, np.repeat(np.asarray(design.group_idx)[None], R, 0), rng, phi=phi[idx])
    return to_constrained(z.reshape(-1, z.shape[-1]), hp.unit_prior.kinds).reshape(z.shape), idx


# ---- simulation ----

@torch.no_grad()
def simulate(obs: Observed, theta: np.ndarray, sim_fn, gen: torch.Generator) -> tuple[np.ndarray, ...]:
    """theta (R, U, D) -> rt (R, n_total) float32, choice_right (R, n_total) bool, timeout (R, n_total) bool."""
    R, U, D = theta.shape
    order = np.argsort(-obs.n, kind="stable")
    n_sorted = obs.n[order]
    th = torch.from_numpy(theta[:, order].transpose(1, 0, 2).reshape(U * R, D).astype(np.float32))
    n_total = int(obs.n.sum())
    out_rt = np.empty((R, n_total), dtype=np.float32)
    out_ch = np.empty((R, n_total), dtype=bool)
    out_to = np.zeros((R, n_total), dtype=bool)
    prev_c = torch.zeros(U * R)
    prev_o = torch.zeros(U * R)
    t0 = time.time()
    for t in range(int(n_sorted[0])):
        n_act = int((n_sorted > t).sum())
        B = n_act * R
        g = obs.offset[order[:n_act]] + t
        rows = np.repeat(g, R)
        start = torch.from_numpy(obs.session_start[rows])
        prev_c[:B] = torch.where(start, 0.0, prev_c[:B])
        prev_o[:B] = torch.where(start, 0.0, prev_o[:B])
        kw = dict(mu_sensory=float(cfg.MU_SENSORY), p_success=float(cfg.P_SUCCESS), pulse_generator=gen)
        x, hit, _ = sim_fn(th[:B], pulse_sides=obs.stimulus(rows, gen), prev_choice_signed=prev_c[:B],
                           prev_outcome_signed=prev_o[:B], **kw)
        for _ in range(int(MAX_TIMEOUT_TRIES)):
            bad = (~hit).nonzero(as_tuple=True)[0]
            if bad.numel() == 0:
                break
            x2, hit2, _ = sim_fn(th[bad], pulse_sides=obs.stimulus(rows[bad.numpy()], gen),
                                 prev_choice_signed=prev_c[bad], prev_outcome_signed=prev_o[bad], **kw)
            x[bad], hit[bad] = x2, hit2
        to = ~hit
        if bool(to.any()):
            x[to, 0] = float(T_MAX)
            x[to, 1] = torch.randint(0, 2, (int(to.sum()),), generator=gen).float()
        ch = x[:, 1] >= 0.5
        ok = ch == torch.from_numpy(obs.correct_right[rows])
        prev_c[:B] = torch.where(ch, 1.0, -1.0)
        prev_o[:B] = torch.where(ok, 1.0, -1.0)
        out_rt[:, g] = x[:, 0].view(n_act, R).T.numpy()
        out_ch[:, g] = ch.view(n_act, R).T.numpy()
        out_to[:, g] = to.view(n_act, R).T.numpy()
        if t % 64 == 0:
            print(f"  trial {t}/{int(n_sorted[0])}: {n_act} units active, {time.time() - t0:.0f}s", flush=True)
    return out_rt, out_ch, out_to


def main() -> None:
    fit_dir = os.environ["FIT_DIR"]
    mode = os.environ.get("MODE", "unit")
    if mode not in ("unit", "population"):
        raise SystemExit(f"MODE must be unit or population, got {mode!r}")
    R = int(os.environ.get("R", "25"))
    seed = int(os.environ.get("SEED", "0"))
    sge_task = os.environ.get("SGE_TASK_ID", "1")
    task = int(os.environ.get("TASK", sge_task if sge_task.isdigit() else "1"))
    out_dir = os.environ.get("OUT_DIR", os.path.join(fit_dir, f"ppc_{mode}"))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

    manifest, design_d, meta = fit_meta(fit_dir)
    species = species_of(meta["model_name"])
    if species != SPECIES:
        raise SystemExit(f"fit is {species} ({meta['model_name']}) but SPECIES={SPECIES}")
    if "n_pulses" in meta and int(meta["n_pulses"]) != P:
        raise SystemExit(f"corpus has P={meta['n_pulses']} but SPECIES gives P={P}")
    animal = "sessions" in design_d
    design = (AnimalCohortDesign if animal else CohortDesign).from_dict(design_d)
    data_path = manifest["inputs"][0]["path_resolved"]
    stage = manifest.get("stage", meta.get("stage"))
    hp = CohortHyperprior.for_model(meta["model_name"], tuple(design.groups), **meta["hyperprior"])
    sim_fn = select_model(meta["model_name"])[0]

    if animal:
        frames = animal_frames(data_path, species, stage, list(design.sessions))
        ids = list(design.sessions)
        groups = [design.groups[design.animal_group_idx[a]] for a in design.session_animal_idx]
        owners = [design.animals[a] for a in design.session_animal_idx]
        subgroups = groups
    else:
        frames = human_frames(data_path, list(design.subjects))
        ids = owners = list(design.subjects)
        groups = [design.groups[g] for g in design.group_idx]
        sub = pd.read_csv(os.path.splitext(data_path)[0] + "_subjects.csv")
        file_group = dict(zip(sub.subject.astype(str), sub.group_file))
        subgroups = [file_group[s] for s in ids]
    obs = Observed(species, frames, np.asarray(design.n_trials), meta.get("p_success"))
    print(f"{species} {stage or ''} {mode}: {len(ids)} units, {int(obs.n.sum())} trials, groups "
          f"{pd.Series(groups).value_counts().to_dict()}, task {task}, R={R}", flush=True)

    if os.environ.get("CHECK") == "1":
        check_against_loaders(obs, design, data_path, species, meta, stage)
        return

    os.makedirs(out_dir, exist_ok=True)
    obs_path = os.path.join(out_dir, "observed.npz")
    if not os.path.exists(obs_path):
        obs.save(obs_path, ids=np.array(ids), groups=np.array(groups), subgroups=np.array(subgroups),
                 owners=np.array(owners))

    if mode == "unit":
        theta, draws = unit_theta(fit_dir, hp.unit_prior.kinds, len(ids), R, task, seed)
    else:
        theta, draws = population_theta(fit_dir, hp, design, animal, R, task, seed)
    gen = torch.Generator().manual_seed(seed * 100003 + task)
    torch.manual_seed(seed * 100003 + task)
    t0 = time.time()
    rt, ch, to = simulate(obs, theta, sim_fn, gen)
    n_to = int(to.sum())
    print(f"simulated {rt.size} trials in {time.time() - t0:.0f}s, timeouts {n_to} ({100 * n_to / rt.size:.3f}%)",
          flush=True)

    path = os.path.join(out_dir, f"sim_{task:03d}.npz")
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, rt=rt, choice_right=ch, timeout=to, theta=theta.astype(np.float32), draws=draws)
    os.replace(tmp, path)
    with open(os.path.join(out_dir, f"sim_{task:03d}.json"), "w") as f:
        json.dump({"fit_dir": fit_dir, "mode": mode, "species": species, "stage": stage, "task": task, "R": R,
                   "seed": seed, "T_MAX": float(T_MAX), "PULSE_INTERVAL": float(PULSE_INTERVAL), "P": P,
                   "n_units": len(ids), "n_trials": int(obs.n.sum()), "timeouts": n_to,
                   "seconds": round(time.time() - t0, 1), "inputs": [file_provenance(data_path, role="trials_csv")]},
                  f, indent=1)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
