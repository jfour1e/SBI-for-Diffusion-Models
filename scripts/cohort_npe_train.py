#!/usr/bin/env python
"""Train the single-network hierarchical NPE on simulated cohorts.

Training chunks are streamed from disk, BUFFER_CHUNKS at a time, the next buffer loading in a
background thread; validation is held in memory.
Chunks may hold cohorts of different sizes (DESIGN=random corpora); they are padded to a common
unit count and the padding is masked inside the network.

Env vars:
  CORPUS_DIR     default cohort_corpus/lapse_noleak_ar_human_v2
  OUT_DIR        default cohort_npe_runs/pilot
  BATCH          cohorts per step (default 8)
  LR             default 3e-4
  LR_SCHEDULE    constant | cosine (per-epoch, to 0 at MAX_EPOCHS; default constant)
  WEIGHT_DECAY   AdamW weight decay (default 0.0)
  AUX_WEIGHT     weight on the unit-level auxiliary NLL (default 1.0)
  UNIT_HEAD      1 = add the per-unit posterior flow p(z_i | cohort) (default 0)
  UNIT_WEIGHT    weight on the unit flow NLL (default 1.0)
  BUFFER_CHUNKS  training chunks shuffled together (default 8)
  MAX_EPOCHS     default 300
  PATIENCE       epochs without val improvement before stopping (default 20)
  SEED           default 0
  RESUME         1 = continue from OUT_DIR/last.pt if present (default 0)
  INIT_FROM      best.pt to warm-start the weights from (fresh optimizer and schedule)
  REPLAY_DIR     second random-design corpus whose train chunks are mixed in
  REPLAY_CHUNKS  how many REPLAY_DIR train chunks to mix in, a fixed seeded subset (default all)
"""
from __future__ import annotations

import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from sbi_for_diffusion_models.data_simulator import trial_feature_dim
from sbi_for_diffusion_models.models.rt_choice_model import max_num_pulses
from sbi_for_diffusion_models.cohort_npe import (
    AnimalCohortDesign, AnimalCohortEmbedding, AnimalDesignSet, AnimalCohortNPE, CohortDesign, CohortEmbedding,
    CohortHyperprior, CohortNPE, DesignSampler, stack_animal_designs, stack_designs, unpack_x_torch,
)

PACKED = ("x_rt", "x_cat", "x_pulse")
ANIMAL_KEYS = ("n_animals", "animal_group_idx", "n_sessions", "session_animal_idx", "n_trials", "z_animal")
PAD_FILL = {"group_idx": -1, "animal_group_idx": -1, "session_animal_idx": -1}


def read_meta(corpus_dir: str) -> dict:
    with open(os.path.join(corpus_dir, "design.json")) as f:
        return json.load(f)


def layout_from_meta(meta: dict) -> CohortDesign | DesignSampler | AnimalCohortDesign | AnimalDesignSet:
    if "design_set" in meta:
        return AnimalDesignSet.from_dict(meta["design_set"])
    if "design" in meta:
        if "animals" in meta["design"]:
            return AnimalCohortDesign.from_dict(meta["design"])
        return CohortDesign.from_dict(meta["design"])
    return DesignSampler.from_dict(meta["design_sampler"])


def is_animal(layout) -> bool:
    return isinstance(layout, (AnimalCohortDesign, AnimalDesignSet))


def split_files(corpus_dir: str, kind: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(corpus_dir, f"{kind}_*.npz")))
    if not files:
        raise SystemExit(f"no {kind}_*.npz in {corpus_dir}")
    return files


def _pad_units(a: np.ndarray, n_max: int, fill=0) -> np.ndarray:
    if a.shape[1] == n_max:
        return a
    pad = [(0, 0)] * a.ndim
    pad[1] = (0, n_max - a.shape[1])
    return np.pad(a, pad, constant_values=fill)


def _one_file(p, meta: dict) -> dict[str, np.ndarray]:
    out = {"phi": p["phi"], "z": p["z"]}
    if "x" in p:
        out["x"] = p["x"]
    elif "x_int" in p:
        out["x"] = np.concatenate([p["x_rt"][..., None], p["x_int"].astype(np.float16)], -1)
    else:
        out.update({k: p[k] for k in PACKED})
        out["n_pulses"] = int(p["n_pulses"])
    if "condition" in p:
        out["condition"] = p["condition"]
    if "session_animal_idx" in p:
        out.update({k: p[k] for k in ANIMAL_KEYS})
        sai, agi = out["session_animal_idx"].astype(np.int64), out["animal_group_idx"].astype(np.int64)
        valid = sai != -1
        g = np.take_along_axis(agi, np.where(valid, sai, 0), 1)
        out["group_idx"] = np.where(valid, g, -1).astype(np.int8)
    elif "n_units" in p:
        out.update({k: p[k] for k in ("n_units", "group_idx", "n_trials")})
    else:
        out.update(stack_designs([layout_from_meta(meta)] * len(out["phi"])))
    return out


def load_files(files, meta: dict) -> dict[str, np.ndarray]:
    parts = [_one_file(np.load(f), meta) for f in files]
    out = {}
    for k in parts[0]:
        if k == "n_pulses":
            out[k] = parts[0][k]
        elif parts[0][k].ndim < 2 or k == "phi":
            out[k] = np.concatenate([q[k] for q in parts])
        else:
            n_max = max(q[k].shape[1] for q in parts)
            out[k] = np.concatenate([_pad_units(q[k], n_max, PAD_FILL.get(k, 0)) for q in parts])
    return out


def load_split(corpus_dir: str, kind: str) -> dict[str, np.ndarray]:
    out = load_files(split_files(corpus_dir, kind), read_meta(corpus_dir))
    print(f"{kind}: {len(split_files(corpus_dir, kind))} chunks, {out['phi'].shape[0]} cohorts, "
          f"N_max {out['group_idx'].shape[1]}", flush=True)
    return out


def batch_x(d: dict, idx, dev) -> torch.Tensor:
    """Cohorts `idx` of a loaded split as float32 (B, N, T, F) on `dev`."""
    if "x" in d:
        return torch.as_tensor(d["x"][idx], device=dev).float()
    return unpack_x_torch(*(torch.as_tensor(d[k][idx], device=dev) for k in PACKED), d["n_pulses"])


def batch_design(d: dict, idx, dev) -> tuple[torch.Tensor, ...]:
    """Long tensors for cohorts `idx`: (n_trials, group_idx), or for animal corpora
    (n_trials, session_animal_idx, animal_group_idx)."""
    keys = ("n_trials", "session_animal_idx", "animal_group_idx") if "session_animal_idx" in d else ("n_trials", "group_idx")
    return tuple(torch.as_tensor(d[k][idx].astype(np.int64), device=dev) for k in keys)


def build(meta: dict, device, unit_head: bool = False):
    """-> (net, layout, hp); layout is a CohortDesign, DesignSampler, AnimalCohortDesign or AnimalDesignSet."""
    layout = layout_from_meta(meta)
    if "n_pulses" in meta and int(meta["n_pulses"]) != max_num_pulses():
        raise SystemExit(f"corpus has P={meta['n_pulses']} but SPECIES gives P={max_num_pulses()}")
    hp = CohortHyperprior.for_model(meta["model_name"], layout.groups, **meta["hyperprior"])
    trial_dim = trial_feature_dim(max_num_pulses(), ar=True)
    head = dict(unit_head=unit_head, z_loc=hp.unit_prior.loc_arr, z_scale=hp.unit_prior.scale_arr)
    if is_animal(layout):
        if isinstance(layout, AnimalDesignSet):
            s_ref, a_ref = layout.s_ref, layout.a_ref
        else:
            s_ref, a_ref = int(np.median(layout.sessions_per_animal())), layout.n_animals
        emb = AnimalCohortEmbedding(trial_dim=trial_dim, n_groups=layout.n_groups, d_unit=hp.d_unit,
                                    t_ref=layout.t_sim, s_ref=s_ref, a_ref=a_ref)
        net = AnimalCohortNPE(emb, d_phi=hp.d_phi, phi_loc=hp.phi_loc(), phi_scale=hp.phi_scale(), **head)
    else:
        n_ref = layout.n_units if isinstance(layout, CohortDesign) else layout.n_ref
        emb = CohortEmbedding(trial_dim=trial_dim, n_groups=layout.n_groups, d_unit=hp.d_unit,
                              t_ref=layout.t_sim, n_ref=n_ref)
        net = CohortNPE(emb, d_phi=hp.d_phi, phi_loc=hp.phi_loc(), phi_scale=hp.phi_scale(), **head)
    return net.to(device), layout, hp


def main() -> None:
    corpus_dir = os.environ.get("CORPUS_DIR", "cohort_corpus/lapse_noleak_ar_human_v2")
    out_dir = os.environ.get("OUT_DIR", "cohort_npe_runs/pilot")
    batch = int(os.environ.get("BATCH", "8"))
    lr = float(os.environ.get("LR", "3e-4"))
    lr_schedule = os.environ.get("LR_SCHEDULE", "constant")
    wd = float(os.environ.get("WEIGHT_DECAY", "0.0"))
    aux_w = float(os.environ.get("AUX_WEIGHT", "1.0"))
    unit_head = os.environ.get("UNIT_HEAD", "0") == "1"
    unit_w = float(os.environ.get("UNIT_WEIGHT", "1.0"))
    buffer_chunks = int(os.environ.get("BUFFER_CHUNKS", "8"))
    max_epochs = int(os.environ.get("MAX_EPOCHS", "300"))
    patience = int(os.environ.get("PATIENCE", "20"))
    seed = int(os.environ.get("SEED", "0"))
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = read_meta(corpus_dir)
    net, layout, hp = build(meta, dev, unit_head=unit_head)
    print(f"layout: {type(layout).__name__} groups={layout.groups} t_sim={layout.t_sim} "
          f"unit_head={unit_head}", flush=True)

    tr_files = split_files(corpus_dir, "train")
    replay_dir = os.environ.get("REPLAY_DIR")
    if replay_dir:
        if "design_sampler" not in meta or "design_sampler" not in read_meta(replay_dir):
            raise SystemExit("REPLAY_DIR needs random-design corpora on both sides")
        rp = split_files(replay_dir, "train")
        n_rp = int(os.environ.get("REPLAY_CHUNKS", len(rp)))
        rp = [rp[i] for i in sorted(np.random.default_rng(seed).choice(len(rp), n_rp, replace=False))]
        print(f"replay: {len(rp)} chunks from {replay_dir}", flush=True)
        tr_files = tr_files + rp
    va = load_split(corpus_dir, "val")
    print(f"train: {len(tr_files)} chunks (streamed, buffer {buffer_chunks})", flush=True)
    init_from = os.environ.get("INIT_FROM")
    if init_from:
        net.load_state_dict(torch.load(init_from, map_location=dev, weights_only=False)["state_dict"])
        print(f"initialised from {init_from}", flush=True)

    def run(d, idx):
        """-> (flow, aux, unit[, animal]) mean NLLs for cohorts `idx`."""
        x = batch_x(d, idx, dev)
        design = batch_design(d, idx, dev)
        phi = torch.as_tensor(d["phi"][idx], device=dev)
        z_std = torch.as_tensor(hp.standardize_units(d["z"][idx]), device=dev, dtype=torch.float32)
        extra = {}
        if "z_animal" in d:
            extra["z_animal_std"] = torch.as_tensor(hp.standardize_units(d["z_animal"][idx]), device=dev, dtype=torch.float32)
        return tuple(t.mean() for t in net.losses(x, *design, phi, z_std, **extra))

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    if lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    elif lr_schedule == "constant":
        sched = None
    else:
        raise SystemExit(f"unknown LR_SCHEDULE {lr_schedule!r}")
    best, bad, hist, start = float("inf"), 0, [], 0
    last_path = os.path.join(out_dir, "last.pt")
    if os.environ.get("RESUME", "0") == "1" and os.path.exists(last_path):
        st = torch.load(last_path, map_location=dev, weights_only=False)
        if st["max_epochs"] != max_epochs or st["lr_schedule"] != lr_schedule:
            raise SystemExit("RESUME needs the original MAX_EPOCHS and LR_SCHEDULE")
        net.load_state_dict(st["state_dict"])
        opt.load_state_dict(st["opt"])
        if sched is not None:
            sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"].cpu())
        best, bad, hist, start = st["best"], st["bad"], st["hist"], st["epoch"] + 1
        print(f"resumed from epoch {st['epoch']}; best val_flow {best:.4f}", flush=True)
    n_va = va["phi"].shape[0]
    loader = ThreadPoolExecutor(max_workers=1)
    for epoch in range(start, max_epochs):
        t0 = time.time()
        net.train()
        tr = None
        n_steps = n_skip = 0
        order = rng.permutation(len(tr_files))
        groups = [[tr_files[i] for i in order[c:c + buffer_chunks]] for c in range(0, len(order), buffer_chunks)]
        nxt = loader.submit(load_files, groups[0], meta)
        for g in range(len(groups)):
            buf = nxt.result()
            if g + 1 < len(groups):
                nxt = loader.submit(load_files, groups[g + 1], meta)
            perm = rng.permutation(buf["phi"].shape[0])
            for i in range(0, len(perm) - batch + 1, batch):
                parts = run(buf, np.sort(perm[i:i + batch]))
                loss = parts[0] + aux_w * parts[1] + unit_w * sum(parts[2:])
                if not torch.isfinite(loss):
                    n_skip += 1
                    continue
                opt.zero_grad()
                loss.backward()
                if not torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)):
                    n_skip += 1
                    continue
                opt.step()
                vals = np.array([t.item() for t in parts])
                tr = vals if tr is None else tr + vals
                n_steps += 1
        lr_epoch = opt.param_groups[0]["lr"]
        if sched is not None:
            sched.step()
        net.eval()
        vl = np.zeros(len(tr))
        with torch.no_grad():
            for i in range(0, n_va, batch):
                parts = run(va, np.arange(i, min(i + batch, n_va)))
                w = min(batch, n_va - i) / n_va
                vl += np.array([t.item() for t in parts]) * w
        tr = tr / n_steps
        va_f = float(vl[0])
        names = ["flow", "aux", "unit", "animal"][:len(tr)]
        if not unit_head:
            names = names[:2]
        row = {"epoch": epoch}
        row.update({f"train_{n}": float(tr[j]) for j, n in enumerate(names)})
        row.update({f"val_{n}": float(vl[j]) for j, n in enumerate(names)})
        row.update({"lr": lr_epoch, "skipped": n_skip, "sec": time.time() - t0})
        hist.append(row)
        print(json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
        with open(os.path.join(out_dir, "history.json"), "w") as f:
            json.dump(hist, f, indent=1)
        if va_f < best - 1e-3:
            best, bad = va_f, 0
            torch.save({"state_dict": net.state_dict(), "meta": meta, "epoch": epoch,
                        "val_flow": va_f, "aux_weight": aux_w, "weight_decay": wd,
                        "unit_head": unit_head, "unit_weight": unit_w,
                        "lr": lr, "lr_schedule": lr_schedule, "max_epochs": max_epochs, "seed": seed,
                        "n_train_chunks": len(tr_files), "init_from": init_from,
                        "replay_dir": replay_dir}, os.path.join(out_dir, "best.pt"))
        else:
            bad += 1
        torch.save({"state_dict": net.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict() if sched is not None else None,
                    "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "best": best, "bad": bad, "hist": hist, "epoch": epoch,
                    "max_epochs": max_epochs, "lr_schedule": lr_schedule}, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
        if bad >= patience:
            print(f"early stop at epoch {epoch}; best val_flow {best:.4f}", flush=True)
            break


if __name__ == "__main__":
    main()
