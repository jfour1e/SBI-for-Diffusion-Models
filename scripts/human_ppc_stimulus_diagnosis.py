"""Human PPC under different treatments of the recorded (response-truncated) pulse
strings, with a marmoset truncation control.

Variants (VARIANTS env var):
  trunc          stored pulses, zero-padded past the recorded string
  ext            bins past the recorded string re-drawn from the trial's (p_R, p_L)
  ext_full       every bin re-drawn from (p_R, p_L)
  *_nolapse      same with p_lapse set to 0
  prior_ext      theta from the human v2 prior instead of the posterior
  marm_trunc     marmoset units with pulses truncated at the animal's own RT

Usage:
  PYTHONPATH=src OMP_NUM_THREADS=12 R_PPC=20 VARIANTS=trunc,ext \
    .venv/bin/python scripts/human_ppc_stimulus_diagnosis.py
"""
from __future__ import annotations

import json
import math
import os
import re
import time

import numpy as np
import pandas as pd
import torch

torch.distributions.Distribution.set_default_validate_args(False)

from sbi_for_diffusion_models.model_specs import model_spec
from sbi_for_diffusion_models.run_config import (
    MAX_TIMEOUT_TRIES, PULSE_INTERVAL, RUN_CONFIG_PARAMS, T_MAX,
)

cfg = RUN_CONFIG_PARAMS
P_MAX = int(float(T_MAX) / float(PULSE_INTERVAL))

R_PPC = int(os.environ.get("R_PPC", "20"))
SEED = int(os.environ.get("SEED", "0"))
OUTDIR = os.environ.get("OUTDIR", "hierarchical/human_accuracy_misfit")
CHUNK_UNITS = int(os.environ.get("CHUNK_UNITS", "128"))
THREADS = int(os.environ.get("OMP_NUM_THREADS", "12"))
LIMIT_UNITS = int(os.environ.get("LIMIT_UNITS", "0"))
# "+" or ":" also accepted as separators (qsub -v splits on commas)
VARIANTS = tuple(v for v in re.split(r"[,+:]", os.environ.get("VARIANTS", "trunc+ext")) if v)
MARM_LIMIT = int(os.environ.get("MARM_LIMIT", "150"))

HUMAN_CSV = "ALLspecies_trials_FINAL.csv.gz"
MARM_CSV = "/projectnb/ssmsvi/rsenne/data_marmoset/marmoset_data.csv.gz"
HUMAN_UNITS = "group_outputs_humans_v2ann/all_subjects.csv"
HUMAN_POST = "group_outputs_humans_v2ann/subjects"
MARM_UNITS = "group_outputs_sessions_v2ann2/all_sessions.csv"
MARM_POST = "group_outputs_sessions_v2ann2/animals"

MODEL_HUMAN = "lapse_noleak_ar_human_v2"
MODEL_MARM = "lapse_noleak_ar_v2"
STATS = ["accuracy", "mean_rt", "sd_rt", "mean_log_rt", "frac_timeout"]


# ---------------------------------------------------------------------------
# unit assembly
# ---------------------------------------------------------------------------

def _bits(strings: pd.Series) -> np.ndarray:
    s = strings.fillna("").astype(str).str.ljust(P_MAX, "0").str.slice(0, P_MAX)
    buf = "".join(s.tolist()).encode("ascii")
    return (np.frombuffer(buf, dtype=np.uint8).reshape(-1, P_MAX) == ord("1"))


def build_human_units() -> list[dict]:
    from sbi_for_diffusion_models.load_human import derive_stage_cat
    units = pd.read_csv(HUMAN_UNITS)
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
        L, R = _bits(g.flashes_left), _bits(g.flashes_right)
        n_shown = np.minimum(g.flashes_left.astype(str).str.len().to_numpy(), P_MAX)
        p_r = pd.to_numeric(g.probflashright, errors="coerce").to_numpy(float)
        p_l = pd.to_numeric(g.probflashleft, errors="coerce").to_numpy(float)
        # fall back to the complement / 0.5 when a probability is missing
        p_r = np.where(np.isfinite(p_r), p_r, np.where(np.isfinite(p_l), 1.0 - p_l, 0.5))
        p_l = np.where(np.isfinite(p_l), p_l, 1.0 - p_r)
        out.append(dict(
            unit=subj, animal=subj, stage=None, group=grp[subj],
            post=os.path.join(HUMAN_POST, subj, "posterior.npy"),
            pulses=(R.astype(np.float32) - L.astype(np.float32)),
            n_shown=n_shown.astype(np.int64),
            p_r=p_r.astype(np.float32), p_l=p_l.astype(np.float32),
            correct_right=(g.correct_side.to_numpy() == "right"),
            rt=g.rt.to_numpy(float),
            correct=(g.choice.to_numpy() == g.correct_side.to_numpy()).astype(float),
        ))
    return out


def build_marmoset_units(truncate: bool) -> list[dict]:
    from sbi_for_diffusion_models.hierarchical.io import session_dirname
    units = pd.read_csv(MARM_UNITS)
    keep = set(zip(units.animal, units.stage, units.session_datetime))
    df = pd.read_csv(MARM_CSV, compression="infer",
                     dtype={"flashes_left": str, "flashes_right": str})
    df = df.rename(columns={"name": "animal"})
    df = df[[k in keep for k in zip(df.animal, df.stage, df.session_datetime)]].copy()
    df["rt"] = df.rt.astype(float)
    df = df[np.isfinite(df.rt) & (df.rt > 0)].copy().reset_index(drop=True)
    L, R = _bits(df.flashes_left), _bits(df.flashes_right)
    pulses = np.zeros(L.shape, dtype=np.float32)
    pulses[R & ~L] = 1.0
    pulses[L] = -1.0
    out = []
    for (a, st, sd), idx in df.groupby(["animal", "stage", "session_datetime"],
                                       sort=False).indices.items():
        idx = np.sort(idx)
        g = df.iloc[idx]
        rt = g.rt.to_numpy(float)
        n_shown = np.minimum(np.floor(rt / float(PULSE_INTERVAL)).astype(np.int64), P_MAX)
        pul = pulses[idx].copy()
        if truncate:
            m = np.arange(P_MAX)[None, :] >= n_shown[:, None]
            pul[m] = 0.0
        out.append(dict(
            unit=f"{a}|{st}|{sd}", animal=a, stage=st, group=str(g.group.iloc[0]),
            post=os.path.join(MARM_POST, a, st, session_dirname(sd), "posterior.npy"),
            pulses=pul,
            n_shown=(n_shown if truncate else np.full(len(rt), P_MAX, dtype=np.int64)),
            p_r=np.full(len(rt), np.nan, np.float32), p_l=np.full(len(rt), np.nan, np.float32),
            correct_right=(g.correct_side.to_numpy() == "right"),
            rt=rt,
            correct=(g.choice.to_numpy() == g.correct_side.to_numpy()).astype(float),
        ))
    return out


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------

def simulate_units(units, sim_fn, *, extend: str, zero_lapse: bool,
                   theta_source, gen: torch.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (n_units, R, len(STATS)) summaries and the (n_units, R, n_theta) theta used.

    extend: "none" (stored pulses), "beyond" (bins >= n_shown re-drawn from p_r/p_l),
    or "all" (every bin re-drawn).
    """
    order = np.argsort([-len(u["rt"]) for u in units])
    res = np.full((len(units), R_PPC, len(STATS)), np.nan, dtype=np.float64)
    th_used = None
    n_timeout = n_trials_sim = 0
    t0 = time.time()
    for c0 in range(0, len(order), CHUNK_UNITS):
        sel = order[c0:c0 + CHUNK_UNITS]
        Ts = np.array([len(units[i]["rt"]) for i in sel])
        U, Tmax = len(sel), int(Ts.max())
        theta = np.stack([theta_source(units[i], i) for i in sel]).astype(np.float32)
        if zero_lapse:
            theta[:, :, 4] = 0.0
        if th_used is None:
            th_used = np.full((len(units), R_PPC, theta.shape[2]), np.nan, np.float32)
        for j, i in enumerate(sel):
            th_used[i] = theta[j]
        n_th = theta.shape[2]
        pulses = np.zeros((U, Tmax, P_MAX), dtype=np.float32)
        n_shown = np.zeros((U, Tmax), dtype=np.int64)
        p_r = np.zeros((U, Tmax), dtype=np.float32)
        p_l = np.zeros((U, Tmax), dtype=np.float32)
        corr_r = np.zeros((U, Tmax), dtype=bool)
        for j, i in enumerate(sel):
            T = Ts[j]
            pulses[j, :T] = units[i]["pulses"]
            n_shown[j, :T] = units[i]["n_shown"]
            p_r[j, :T] = units[i]["p_r"]
            p_l[j, :T] = units[i]["p_l"]
            corr_r[j, :T] = units[i]["correct_right"]
        th = torch.from_numpy(theta.reshape(U * R_PPC, n_th))
        pul = torch.from_numpy(pulses)
        nsh = torch.from_numpy(n_shown)
        pR = torch.from_numpy(p_r)
        pL = torch.from_numpy(p_l)
        cr = torch.from_numpy(corr_r)
        prev_c = torch.zeros(U * R_PPC)
        prev_o = torch.zeros(U * R_PPC)
        sim_rt = torch.full((U, R_PPC, Tmax), float("nan"))
        sim_ok = torch.zeros((U, R_PPC, Tmax), dtype=torch.float32)
        sim_to = torch.zeros((U, R_PPC, Tmax), dtype=torch.float32)
        kidx = torch.arange(P_MAX).view(1, -1)
        for t in range(Tmax):
            n_act = int((Ts > t).sum())
            if n_act == 0:
                break
            B = n_act * R_PPC
            p_t = pul[:n_act, t, :].repeat_interleave(R_PPC, dim=0).clone()
            if extend != "none":
                nsh_t = nsh[:n_act, t].repeat_interleave(R_PPC).view(-1, 1)
                pr_t = pR[:n_act, t].repeat_interleave(R_PPC).view(-1, 1)
                pl_t = pL[:n_act, t].repeat_interleave(R_PPC).view(-1, 1)
                fill = kidx >= (0 if extend == "all" else nsh_t)
                uR = torch.rand((B, P_MAX), generator=gen)
                uL = torch.rand((B, P_MAX), generator=gen)
                new = (uR < pr_t).float() - (uL < pl_t).float()
                p_t = torch.where(fill, new, p_t)
            x_raw, hit, _ = sim_fn(
                th[:B], mu_sensory=float(cfg.MU_SENSORY), pulse_sides=p_t,
                p_success=float(cfg.P_SUCCESS), pulse_generator=gen,
                prev_choice_signed=prev_c[:B], prev_outcome_signed=prev_o[:B],
            )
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
            sim_to[:n_act, :, t] = bad.float().view(n_act, R_PPC)
            tgt = cr[:n_act, t].unsqueeze(1).expand(n_act, R_PPC).reshape(-1)
            ok = (ch_r == tgt).to(torch.float32)
            sim_ok[:n_act, :, t] = ok.view(n_act, R_PPC)
            prev_c[:B] = torch.where(ch_r, 1.0, -1.0)
            prev_o[:B] = torch.where(ok > 0.5, 1.0, -1.0)
            if B < len(prev_c):
                prev_c[B:] = 0.0
                prev_o[B:] = 0.0
        rt_np, ok_np, to_np = sim_rt.numpy(), sim_ok.numpy(), sim_to.numpy()
        for j, i in enumerate(sel):
            T = Ts[j]
            rt = rt_np[j, :, :T]
            res[i, :, 0] = ok_np[j, :, :T].mean(axis=1)
            res[i, :, 1] = rt.mean(axis=1)
            res[i, :, 2] = rt.std(axis=1, ddof=1)
            res[i, :, 3] = np.log(np.maximum(rt, 1e-6)).mean(axis=1)
            res[i, :, 4] = to_np[j, :, :T].mean(axis=1)
        print(f"  chunk {c0 // CHUNK_UNITS + 1}: U={U} Tmax={Tmax} "
              f"{time.time() - t0:.0f}s", flush=True)
    print(f"  {n_trials_sim} trial-sims, timeouts {n_timeout} "
          f"({100 * n_timeout / max(n_trials_sim, 1):.3f}%)", flush=True)
    return res, th_used


def posterior_sampler(rng: np.random.Generator):
    def f(u, i):
        post = np.load(u["post"]).astype(np.float32)
        return post[rng.integers(0, len(post), size=R_PPC)]
    return f


def prior_sampler(prior, rng: np.random.Generator):
    def f(u, i):
        with torch.no_grad():
            return prior.sample((R_PPC,)).numpy().astype(np.float32)
    return f


def summarise(units, sim, label, species) -> dict:
    obs_acc = np.array([u["correct"].mean() for u in units])
    obs_rt = np.array([u["rt"].mean() for u in units])
    obs_sd = np.array([u["rt"].std(ddof=1) for u in units])
    obs_lrt = np.array([np.log(u["rt"]).mean() for u in units])
    return dict(
        variant=label, species=species, n_units=len(units), R=R_PPC,
        obs_accuracy=float(obs_acc.mean()), ppc_accuracy=float(np.nanmean(sim[:, :, 0])),
        acc_gap=float(np.nanmean(sim[:, :, 0]) - obs_acc.mean()),
        obs_mean_rt=float(obs_rt.mean()), ppc_mean_rt=float(np.nanmean(sim[:, :, 1])),
        obs_sd_rt=float(obs_sd.mean()), ppc_sd_rt=float(np.nanmean(sim[:, :, 2])),
        obs_mean_log_rt=float(obs_lrt.mean()),
        ppc_mean_log_rt=float(np.nanmean(sim[:, :, 3])),
        ppc_frac_timeout=float(np.nanmean(sim[:, :, 4])),
        ppc_acc_lo=float(np.nanpercentile(sim[:, :, 0].mean(axis=0), 2.5)),
        ppc_acc_hi=float(np.nanpercentile(sim[:, :, 0].mean(axis=0), 97.5)),
    )


def main() -> None:
    torch.set_num_threads(THREADS)
    os.makedirs(OUTDIR, exist_ok=True)
    sim_h = model_spec(MODEL_HUMAN)[0]
    sim_m = model_spec(MODEL_MARM)[0]
    hu = mu = None
    rows, per_unit_frames = [], []
    for variant in VARIANTS:
        print(f"=== {variant} ===", flush=True)
        gen = torch.Generator(); gen.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        if variant.startswith("marm"):
            trunc = (variant != "marm_notrunc")
            key = "marm_t" if trunc else "marm_n"
            if mu is None:
                mu = {}
            if key not in mu:
                allu = build_marmoset_units(truncate=trunc)
                if MARM_LIMIT and MARM_LIMIT < len(allu):
                    # fixed-seed subsample
                    keep = np.random.default_rng(12345).permutation(len(allu))[:MARM_LIMIT]
                    allu = [allu[i] for i in sorted(keep)]
                mu[key] = allu
            units, sim_fn, species = mu[key], sim_m, "marmoset"
            extend, zl, src = "none", False, posterior_sampler(rng)
        else:
            if hu is None:
                hu = build_human_units()
                if LIMIT_UNITS:
                    hu = hu[:LIMIT_UNITS]
            units, sim_fn, species = hu, sim_h, "human"
            extend = {"trunc": "none", "trunc_nolapse": "none", "ext": "beyond",
                      "ext_nolapse": "beyond", "ext_full": "all",
                      "prior_ext": "beyond", "prior_trunc": "none"}[variant]
            zl = variant.endswith("_nolapse")
            if variant.startswith("prior"):
                prior = model_spec(MODEL_HUMAN)[1]()
                torch.manual_seed(SEED)
                src = prior_sampler(prior, rng)
            else:
                src = posterior_sampler(rng)
        print(f"  {species}: {len(units)} units, "
              f"{sum(len(u['rt']) for u in units)} trials", flush=True)
        sim, th = simulate_units(units, sim_fn, extend=extend, zero_lapse=zl,
                                 theta_source=src, gen=gen)
        rows.append(summarise(units, sim, variant, species))
        print(json.dumps(rows[-1], indent=2), flush=True)
        pu = pd.DataFrame(dict(
            variant=variant, species=species,
            unit=[u["unit"] for u in units], group=[u["group"] for u in units],
            n_trials=[len(u["rt"]) for u in units],
            obs_accuracy=[u["correct"].mean() for u in units],
            obs_mean_rt=[u["rt"].mean() for u in units],
            obs_sd_rt=[u["rt"].std(ddof=1) for u in units],
            ppc_accuracy=sim[:, :, 0].mean(axis=1),
            ppc_mean_rt=sim[:, :, 1].mean(axis=1),
            ppc_sd_rt=sim[:, :, 2].mean(axis=1),
            ppc_mean_log_rt=sim[:, :, 3].mean(axis=1),
            ppc_frac_timeout=sim[:, :, 4].mean(axis=1),
        ))
        per_unit_frames.append(pu)
        np.savez_compressed(os.path.join(OUTDIR, f"sim_{variant}.npz"),
                            sim=sim, theta=th, stats=np.array(STATS),
                            unit=np.array([u["unit"] for u in units]),
                            group=np.array([u["group"] for u in units]))
        pd.DataFrame(rows).to_csv(
            os.path.join(OUTDIR, "variant_summary.csv"), index=False)
        pd.concat(per_unit_frames, ignore_index=True).to_csv(
            os.path.join(OUTDIR, "variant_per_unit.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
