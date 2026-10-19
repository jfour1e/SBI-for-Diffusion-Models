"""Lossless compact storage of cohort features x (..., F) = [log_rt, choice, prev_choice, prev_outcome, pulses].

packed: x_rt float16, x_cat int8 (the three categorical columns), x_pulse uint8 with four
2-bit pulse codes (value + 1) per byte. 15 bytes per trial at P=40 instead of 44.
"""
from __future__ import annotations

import numpy as np
import torch

N_CAT = 3
_SHIFTS = np.array([0, 2, 4, 6], dtype=np.uint8)


def pack_x(x: np.ndarray) -> dict[str, np.ndarray]:
    rest = x[..., 1:]
    if not np.array_equal(rest, np.round(rest)):
        raise ValueError("non-integer feature column; packed storage would be lossy")
    pulses = rest[..., N_CAT:]
    if pulses.min() < -1 or pulses.max() > 1:
        raise ValueError("pulse values outside {-1, 0, 1}")
    P = pulses.shape[-1]
    n_bytes = -(-P // 4)
    code = np.zeros(pulses.shape[:-1] + (n_bytes * 4,), dtype=np.uint8)
    code[..., :P] = pulses + 1
    code = code.reshape(*pulses.shape[:-1], n_bytes, 4) << _SHIFTS
    return {
        "x_rt": x[..., 0].astype(np.float16),
        "x_cat": rest[..., :N_CAT].astype(np.int8),
        "x_pulse": np.bitwise_or.reduce(code, axis=-1).astype(np.uint8),
        "n_pulses": np.int64(P),
    }


def unpack_x(d, dtype=np.float32) -> np.ndarray:
    P = int(d["n_pulses"])
    packed = np.asarray(d["x_pulse"])
    code = (packed[..., None] >> _SHIFTS) & 3
    pulses = code.reshape(*packed.shape[:-1], -1)[..., :P].astype(dtype) - 1
    return np.concatenate([np.asarray(d["x_rt"])[..., None].astype(dtype),
                           np.asarray(d["x_cat"]).astype(dtype), pulses], -1)


def unpack_x_torch(x_rt: torch.Tensor, x_cat: torch.Tensor, x_pulse: torch.Tensor, n_pulses: int,
                   dtype=torch.float32) -> torch.Tensor:
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=x_pulse.device)
    code = torch.bitwise_right_shift(x_pulse[..., None], shifts) & 3
    pulses = code.reshape(*x_pulse.shape[:-1], -1)[..., :n_pulses].to(dtype) - 1
    return torch.cat([x_rt[..., None].to(dtype), x_cat.to(dtype), pulses], -1)


def is_packed(d) -> bool:
    return "x_pulse" in d
