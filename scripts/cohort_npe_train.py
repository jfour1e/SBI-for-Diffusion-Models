#!/usr/bin/env python
"""Train the single-network hierarchical NPE on simulated cohorts.

Training chunks are streamed from disk, BUFFER_CHUNKS at a time; validation is held in memory.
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
"""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np
import torch

from sbi_for_diffusion_models.data_simulator import trial_feature_dim
from sbi_for_diffusion_models.models.rt_choice_model import max_num_pulses
from sbi_for_diffusion_models.cohort_npe import (
    CohortDesign, CohortEmbedding, CohortHyperprior, CohortNPE, DesignSampler, stack_designs,
    unpack_x_torch,
)

PACKED = ("x_rt", "x_cat", "x_pulse")


def read_meta(corpus_dir: str) -> dict:
    with open(os.path.join(corpus_dir, "design.json")) as f:
        return json.load(f)


def layout_from_meta(meta: dict) -> CohortDesign | DesignSampler:
    if "design" in meta:
        return CohortDesign.from_dict(meta["design"])
    return DesignSampler.from_dict(meta["design_sampler"])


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
    if "n_units" in p:
        out.update({k: p[k] for k in ("n_units", "group_idx", "n_trials")})
    else:
        out.update(stack_designs([layout_from_meta(meta)] * len(out["phi"])))
    return out


def load_files(files, meta: dict) -> dict[str, np.ndarray]:
    parts = [_one_file(np.load(f), meta) for f in files]
    n_max = max(q["group_idx"].shape[1] for q in parts)
    fill = {"group_idx": -1}
    out = {}
    for k in parts[0]:
        if k == "n_pulses":
            out[k] = parts[0][k]
        elif k in ("phi", "n_units"):
            out[k] = np.concatenate([q[k] for q in parts])
        else:
            out[k] = np.concatenate([_pad_units(q[k], n_max, fill.get(k, 0)) for q in parts])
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


def batch_design(d: dict, idx, dev) -> tuple[torch.Tensor, torch.Tensor]:
    """(n_trials (B, N), group_idx (B, N)) long tensors for cohorts `idx`."""
    return (torch.as_tensor(d["n_trials"][idx].astype(np.int64), device=dev),
            torch.as_tensor(d["group_idx"][idx].astype(np.int64), device=dev))


def build(meta: dict, device, unit_head: bool = False) -> tuple[CohortNPE, CohortDesign | DesignSampler, CohortHyperprior]:
    layout = layout_from_meta(meta)
    hp = CohortHyperprior.for_model(meta["model_name"], layout.groups, **meta["hyperprior"])
    n_ref = layout.n_units if isinstance(layout, CohortDesign) else layout.n_ref
    emb = CohortEmbedding(trial_dim=trial_feature_dim(max_num_pulses(), ar=True),
                          n_groups=layout.n_groups, d_unit=hp.d_unit,
                          t_ref=layout.t_sim, n_ref=n_ref)
    net = CohortNPE(emb, d_phi=hp.d_phi, phi_loc=hp.phi_loc(), phi_scale=hp.phi_scale(),
                    unit_head=unit_head, z_loc=hp.unit_prior.loc_arr, z_scale=hp.unit_prior.scale_arr)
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
    va = load_split(corpus_dir, "val")
    print(f"train: {len(tr_files)} chunks (streamed, buffer {buffer_chunks})", flush=True)

    def run(d, idx):
        x = batch_x(d, idx, dev)
        n_trials, group_idx = batch_design(d, idx, dev)
        phi = torch.as_tensor(d["phi"][idx], device=dev)
        z_std = torch.as_tensor(hp.standardize_units(d["z"][idx]), device=dev, dtype=torch.float32)
        flow_nll, aux_nll, unit_nll = net.losses(x, n_trials, group_idx, phi, z_std)
        return flow_nll.mean(), aux_nll.mean(), unit_nll.mean()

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
        torch.set_rng_state(st["torch_rng"])
        best, bad, hist, start = st["best"], st["bad"], st["hist"], st["epoch"] + 1
        print(f"resumed from epoch {st['epoch']}; best val_flow {best:.4f}", flush=True)
    n_va = va["phi"].shape[0]
    for epoch in range(start, max_epochs):
        t0 = time.time()
        net.train()
        tr_f = tr_a = tr_u = 0.0
        n_steps = 0
        order = rng.permutation(len(tr_files))
        for c in range(0, len(order), buffer_chunks):
            buf = load_files([tr_files[i] for i in order[c:c + buffer_chunks]], meta)
            perm = rng.permutation(buf["phi"].shape[0])
            for i in range(0, len(perm) - batch + 1, batch):
                f, a, u = run(buf, np.sort(perm[i:i + batch]))
                loss = f + aux_w * a + unit_w * u
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                tr_f += f.item(); tr_a += a.item(); tr_u += u.item(); n_steps += 1
        lr_epoch = opt.param_groups[0]["lr"]
        if sched is not None:
            sched.step()
        net.eval()
        va_f = va_a = va_u = 0.0
        with torch.no_grad():
            for i in range(0, n_va, batch):
                f, a, u = run(va, np.arange(i, min(i + batch, n_va)))
                w = min(batch, n_va - i) / n_va
                va_f += f.item() * w; va_a += a.item() * w; va_u += u.item() * w
        row = {"epoch": epoch, "train_flow": tr_f / n_steps, "train_aux": tr_a / n_steps,
               "val_flow": va_f, "val_aux": va_a, "lr": lr_epoch, "sec": time.time() - t0}
        if unit_head:
            row.update({"train_unit": tr_u / n_steps, "val_unit": va_u})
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
                        "n_train_chunks": len(tr_files)}, os.path.join(out_dir, "best.pt"))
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
