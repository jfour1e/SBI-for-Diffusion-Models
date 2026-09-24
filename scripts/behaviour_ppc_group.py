"""Posterior-predictive check on behavioural group differences.

Each stage-1 unit (marmoset session / human subject) is re-simulated R times from its own
posterior using its presented pulses; accuracy / RT summaries are then contrasted between
groups (per stage for marmosets) and compared to the observed differences.

Usage:
  PYTHONPATH=src OMP_NUM_THREADS=12 R_PPC=20 SPECIES=marmoset \
    .venv/bin/python scripts/behaviour_ppc_group.py
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

torch.distributions.Distribution.set_default_validate_args(False)

from sbi_for_diffusion_models.hierarchical.io import session_dirname
from sbi_for_diffusion_models.model_specs import model_spec
from sbi_for_diffusion_models.run_config import (
    MAX_TIMEOUT_TRIES, PULSE_INTERVAL, RUN_CONFIG_PARAMS, T_MAX,
)

cfg = RUN_CONFIG_PARAMS
P_MAX = int(float(T_MAX) / float(PULSE_INTERVAL))

SPECIES = os.environ.get("SPECIES", "marmoset")
R_PPC = int(os.environ.get("R_PPC", "20"))
SEED = int(os.environ.get("SEED", "0"))
OUTDIR = os.environ.get("OUTDIR", "hierarchical/behaviour_vs_params")
CHUNK_UNITS = int(os.environ.get("CHUNK_UNITS", "256"))
THREADS = int(os.environ.get("OMP_NUM_THREADS", "12"))
LIMIT_UNITS = int(os.environ.get("LIMIT_UNITS", "0"))   # >0: only the first N units

MARM_CSV = "/projectnb/ssmsvi/rsenne/data_marmoset/marmoset_data.csv.gz"
HUMAN_CSV = "ALLspecies_trials_FINAL.csv.gz"

CONF = dict(
    marmoset=dict(
        model_name="lapse_noleak_ar_v2",
        units_csv="group_outputs_sessions_v2ann2/all_sessions.csv",
        post_root="group_outputs_sessions_v2ann2/animals",
        reference="WT", groups=["Shank3"], stage_col="stage",
    ),
    human=dict(
        model_name="lapse_noleak_ar_human_v2",
        units_csv="group_outputs_humans_v2ann/all_subjects.csv",
        post_root="group_outputs_humans_v2ann/subjects",
        reference="TD", groups=["ASD", "PMS"], stage_col=None,
    ),
)

STATS = ["accuracy", "mean_rt", "sd_rt", "mean_log_rt"]


# ---- pulse encoding (full presented sequence, not RT-masked) ----

def _bits(strings: pd.Series) -> np.ndarray:
    s = strings.fillna("").astype(str).str.ljust(P_MAX, "0").str.slice(0, P_MAX)
    buf = "".join(s.tolist()).encode("ascii")
    return (np.frombuffer(buf, dtype=np.uint8).reshape(-1, P_MAX) == ord("1"))


def marmoset_pulses(df: pd.DataFrame) -> np.ndarray:
    """Marmoset: exclusive flashes, left takes precedence (matches `load_marmoset`)."""
    L, R = _bits(df.flashes_left), _bits(df.flashes_right)
    p = np.zeros(L.shape, dtype=np.float32)
    p[R & ~L] = 1.0
    p[L] = -1.0
    return p


def human_pulses(df: pd.DataFrame) -> np.ndarray:
    """Human: independent per-side Bernoullis, s = right - left (matches `load_human`)."""
    L, R = _bits(df.flashes_left), _bits(df.flashes_right)
    return (R.astype(np.float32) - L.astype(np.float32))


# ---- unit assembly ----

def build_marmoset_units() -> list[dict]:
    units = pd.read_csv(CONF["marmoset"]["units_csv"])
    keep = set(zip(units.animal, units.stage, units.session_datetime))
    df = pd.read_csv(MARM_CSV, compression="infer",
                     dtype={"flashes_left": str, "flashes_right": str})
    df = df.rename(columns={"name": "animal"})
    df = df[[k in keep for k in zip(df.animal, df.stage, df.session_datetime)]].copy()
    df["rt"] = df.rt.astype(float)
    df = df[np.isfinite(df.rt) & (df.rt > 0)].copy()
    pulses = marmoset_pulses(df)
    df = df.reset_index(drop=True)
    out = []
    for (a, st, sd), idx in df.groupby(["animal", "stage", "session_datetime"],
                                      sort=False).indices.items():
        idx = np.sort(idx)
        g = df.iloc[idx]
        out.append(dict(
            unit=f"{a}|{st}|{sd}", animal=a, stage=st,
            group=str(g.group.iloc[0]),
            # same directory naming as stage 1
            post=os.path.join(CONF["marmoset"]["post_root"], a, st,
                              session_dirname(sd), "posterior.npy"),
            pulses=pulses[idx],
            correct_right=(g.correct_side.to_numpy() == "right"),
            rt=g.rt.to_numpy(float),
            correct=(g.choice.to_numpy() == g.correct_side.to_numpy()).astype(float),
        ))
    return out


def build_human_units() -> list[dict]:
    from sbi_for_diffusion_models.load_human import derive_stage_cat
    units = pd.read_csv(CONF["human"]["units_csv"])
    grp = dict(zip(units.subject.astype(str), units.group))
    df = pd.read_csv(HUMAN_CSV, compression="infer", low_memory=False,
                     dtype={"flashes_left": str, "flashes_right": str})
    df = df[df.specie == "Human"].copy()
    df["name"] = df.name.astype(str)
    df = df[df.name.isin(grp)].copy()
    out = []
    for subj, g in df.groupby("name", sort=False):
        g = g.sort_values("trial", kind="mergesort", na_position="last").reset_index(drop=True)
        if "stage_cat" not in g.columns or g["stage_cat"].isna().all():
            g["stage_cat"] = derive_stage_cat(g)
        g = g[(g.stage_cat == "test") & (g.outcome != "omission")]
        g = g.dropna(subset=["rt", "choice", "correct_side", "flashes_left", "flashes_right"])
        g = g.reset_index(drop=True)
        g["rt"] = g.rt.astype(float)
        g = g[np.isfinite(g.rt) & (g.rt > 0)].reset_index(drop=True)
        out.append(dict(
            unit=subj, animal=subj, stage=None, group=grp[subj],
            post=os.path.join(CONF["human"]["post_root"], subj, "posterior.npy"),
            pulses=human_pulses(g),
            correct_right=(g.correct_side.to_numpy() == "right"),
            rt=g.rt.to_numpy(float),
            correct=(g.choice.to_numpy() == g.correct_side.to_numpy()).astype(float),
        ))
    return out


# ---- simulation ----

def simulate_units(units: list[dict], sim_fn, rng: np.random.Generator,
                   gen: torch.Generator) -> np.ndarray:
    """Return (n_units, R, 4) simulated summaries in STATS order.

    Units are sorted by descending trial count so the active set at trial t is a prefix.
    """
    order = np.argsort([-len(u["rt"]) for u in units])
    res = np.full((len(units), R_PPC, len(STATS)), np.nan, dtype=np.float64)
    n_timeout = 0
    n_trials_sim = 0
    t_start = time.time()
    for c0 in range(0, len(order), CHUNK_UNITS):
        sel = order[c0:c0 + CHUNK_UNITS]
        sel = sel[np.argsort([-len(units[i]["rt"]) for i in sel])]
        Ts = np.array([len(units[i]["rt"]) for i in sel])
        U, Tmax = len(sel), int(Ts.max())
        theta = np.empty((U, R_PPC, 7), dtype=np.float32)
        pulses = np.zeros((U, Tmax, P_MAX), dtype=np.float32)
        corr_r = np.zeros((U, Tmax), dtype=bool)
        for j, i in enumerate(sel):
            post = np.load(units[i]["post"]).astype(np.float32)
            theta[j] = post[rng.integers(0, len(post), size=R_PPC)]
            T = Ts[j]
            pulses[j, :T] = units[i]["pulses"]
            corr_r[j, :T] = units[i]["correct_right"]
        th = torch.from_numpy(theta.reshape(U * R_PPC, 7))
        pul = torch.from_numpy(pulses)
        cr = torch.from_numpy(corr_r)
        prev_c = torch.zeros(U * R_PPC)
        prev_o = torch.zeros(U * R_PPC)
        sim_rt = torch.full((U, R_PPC, Tmax), float("nan"))
        sim_ok = torch.zeros((U, R_PPC, Tmax), dtype=torch.float32)
        for t in range(Tmax):
            n_act = int((Ts > t).sum())
            if n_act == 0:
                break
            B = n_act * R_PPC
            p_t = pul[:n_act, t, :].repeat_interleave(R_PPC, dim=0)
            x_raw, hit, _ = sim_fn(
                th[:B], mu_sensory=float(cfg.MU_SENSORY), pulse_sides=p_t,
                p_success=float(cfg.P_SUCCESS), pulse_generator=gen,
                prev_choice_signed=prev_c[:B], prev_outcome_signed=prev_o[:B],
            )
            # timeouts: retry with the same pulses, then fall back to (T_MAX, random choice)
            rt_t = x_raw[:, 0].clone()
            ch_r = x_raw[:, 1] >= 0.5
            bad = ~hit
            for _ in range(int(MAX_TIMEOUT_TRIES)):
                idx = bad.nonzero(as_tuple=True)[0]
                if idx.numel() == 0:
                    break
                x2, hit2, _ = sim_fn(
                    th[:B][idx], mu_sensory=float(cfg.MU_SENSORY),
                    pulse_sides=p_t[idx], p_success=float(cfg.P_SUCCESS),
                    pulse_generator=gen, prev_choice_signed=prev_c[:B][idx],
                    prev_outcome_signed=prev_o[:B][idx],
                )
                got = hit2.nonzero(as_tuple=True)[0]
                rows = idx[got]
                rt_t[rows] = x2[got, 0]
                ch_r[rows] = x2[got, 1] >= 0.5
                bad = bad.clone()
                bad[rows] = False
            if bool(bad.any()):
                n_timeout += int(bad.sum())
                rt_t[bad] = float(T_MAX)
                ch_r[bad] = torch.randint(0, 2, (int(bad.sum()),), generator=gen).bool()
            n_trials_sim += B
            sim_rt[:n_act, :, t] = rt_t.view(n_act, R_PPC)
            tgt = cr[:n_act, t].unsqueeze(1).expand(n_act, R_PPC).reshape(-1)
            ok = (ch_r == tgt).to(torch.float32)
            sim_ok[:n_act, :, t] = ok.view(n_act, R_PPC)
            prev_c[:B] = torch.where(ch_r, 1.0, -1.0)
            prev_o[:B] = torch.where(ok > 0.5, 1.0, -1.0)
            if n_act * R_PPC < len(prev_c):
                prev_c[B:] = 0.0
                prev_o[B:] = 0.0
        rt_np = sim_rt.numpy()
        ok_np = sim_ok.numpy()
        for j, i in enumerate(sel):
            T = Ts[j]
            rt = rt_np[j, :, :T]
            res[i, :, 0] = ok_np[j, :, :T].mean(axis=1)
            res[i, :, 1] = rt.mean(axis=1)
            res[i, :, 2] = rt.std(axis=1, ddof=1)
            res[i, :, 3] = np.log(np.maximum(rt, 1e-6)).mean(axis=1)
        print(f"  chunk {c0//CHUNK_UNITS + 1}: {U} units, Tmax={Tmax}, "
              f"{time.time() - t_start:.0f}s elapsed", flush=True)
    print(f"  simulated {n_trials_sim} trials, timeouts {n_timeout} "
          f"({100 * n_timeout / max(n_trials_sim, 1):.3f}%)")
    return res


# ---- group differences, observed and predicted ----

def _welch_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 1 or len(b) < 1:
        return np.nan
    return float(b.mean() - a.mean())


def contrast_table(units: list[dict], sim: np.ndarray, conf: dict) -> pd.DataFrame:
    meta = pd.DataFrame([{k: u[k] for k in ("unit", "animal", "stage", "group")}
                         for u in units])
    obs = pd.DataFrame({
        "accuracy": [u["correct"].mean() for u in units],
        "mean_rt": [u["rt"].mean() for u in units],
        "sd_rt": [u["rt"].std(ddof=1) if len(u["rt"]) > 1 else np.nan for u in units],
        "mean_log_rt": [np.log(u["rt"]).mean() for u in units],
    })
    tab = pd.concat([meta, obs], axis=1)
    ref = conf["reference"]
    stage_col = conf["stage_col"]
    stage_sets = ([(None, np.ones(len(units), bool))] if stage_col is None else
                  [(s, (meta.stage == s).to_numpy())
                   for s in sorted(meta.stage.dropna().unique())]
                  + [("POOLED", np.ones(len(units), bool))])
    rows = []
    for stage, smask in stage_sets:
        for grp in conf["groups"]:
            for level in ("unit", "subject"):
                for si, stat in enumerate(STATS):
                    if level == "unit":
                        ma = smask & (meta.group == ref).to_numpy()
                        mb = smask & (meta.group == grp).to_numpy()
                        obs_d = _welch_delta(tab.loc[ma, stat].to_numpy(),
                                             tab.loc[mb, stat].to_numpy())
                        sim_d = np.array([
                            _welch_delta(sim[ma, r, si], sim[mb, r, si])
                            for r in range(R_PPC)])
                        obs_ref = float(np.nanmean(tab.loc[ma, stat]))
                        sim_ref = float(np.nanmean(sim[ma, :, si]))
                    else:
                        sub = tab.loc[smask].copy()
                        sub["_v"] = tab.loc[smask, stat]
                        agg = sub.groupby(["animal", "group"], as_index=False)["_v"].mean()
                        obs_d = _welch_delta(agg.loc[agg.group == ref, "_v"].to_numpy(),
                                             agg.loc[agg.group == grp, "_v"].to_numpy())
                        obs_ref = float(np.nanmean(agg.loc[agg.group == ref, "_v"]))
                        sim_d, sim_refs = [], []
                        an = tab.animal.to_numpy()
                        gl = tab.group.to_numpy()
                        for r in range(R_PPC):
                            s = pd.DataFrame({"animal": an[smask], "group": gl[smask],
                                              "_v": sim[smask, r, si]})
                            ag = s.groupby(["animal", "group"], as_index=False)["_v"].mean()
                            sim_d.append(_welch_delta(
                                ag.loc[ag.group == ref, "_v"].to_numpy(),
                                ag.loc[ag.group == grp, "_v"].to_numpy()))
                            sim_refs.append(float(np.nanmean(ag.loc[ag.group == ref, "_v"])))
                        sim_d = np.array(sim_d)
                        sim_ref = float(np.mean(sim_refs))
                    lo, med, hi = np.nanpercentile(sim_d, [2.5, 50, 97.5])
                    rows.append(dict(
                        species=conf["species"], stage=stage, group=grp, reference=ref,
                        level=level, statistic=stat,
                        obs_delta=obs_d, ppc_delta_median=float(med),
                        ppc_delta_lo95=float(lo), ppc_delta_hi95=float(hi),
                        ppc_delta_mean=float(np.nanmean(sim_d)),
                        ppc_delta_sd=float(np.nanstd(sim_d)),
                        obs_in_ppc_ci=bool(lo <= obs_d <= hi),
                        ratio_pred_over_obs=(float(med / obs_d)
                                             if np.isfinite(obs_d) and abs(obs_d) > 1e-12
                                             else np.nan),
                        obs_ref_level=obs_ref, ppc_ref_level=sim_ref,
                        n_ref=int((smask & (meta.group == ref).to_numpy()).sum()),
                        n_grp=int((smask & (meta.group == grp).to_numpy()).sum()),
                        R=R_PPC))
    return pd.DataFrame(rows), tab


def main() -> None:
    torch.set_num_threads(THREADS)
    os.makedirs(OUTDIR, exist_ok=True)
    conf = dict(CONF[SPECIES]); conf["species"] = SPECIES
    sim_fn = model_spec(conf["model_name"])[0]
    units = (build_marmoset_units() if SPECIES == "marmoset" else build_human_units())
    if LIMIT_UNITS:
        units = units[:LIMIT_UNITS]
    print(f"{SPECIES}: {len(units)} units, "
          f"{sum(len(u['rt']) for u in units)} trials, R={R_PPC}")
    rng = np.random.default_rng(SEED)
    gen = torch.Generator(); gen.manual_seed(SEED)
    sim = simulate_units(units, sim_fn, rng, gen)
    np.savez_compressed(
        os.path.join(OUTDIR, f"ppc_unit_stats_{SPECIES}.npz"),
        sim=sim, stats=np.array(STATS),
        unit=np.array([u["unit"] for u in units]),
        animal=np.array([u["animal"] for u in units]),
        stage=np.array([str(u["stage"]) for u in units]),
        group=np.array([u["group"] for u in units]))
    tabl, per_unit = contrast_table(units, sim, conf)
    tabl.to_csv(os.path.join(OUTDIR, f"ppc_group_delta_{SPECIES}.csv"), index=False)
    per_unit["ppc_accuracy"] = sim[:, :, 0].mean(axis=1)
    per_unit["ppc_mean_rt"] = sim[:, :, 1].mean(axis=1)
    per_unit["ppc_sd_rt"] = sim[:, :, 2].mean(axis=1)
    per_unit["ppc_mean_log_rt"] = sim[:, :, 3].mean(axis=1)
    per_unit.to_csv(os.path.join(OUTDIR, f"ppc_per_unit_{SPECIES}.csv"), index=False)
    print(f"wrote {OUTDIR}/ppc_group_delta_{SPECIES}.csv")


if __name__ == "__main__":
    main()
