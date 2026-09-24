"""Load the human pulse-task data into NPE-ready session tensors.

Pulses are encoded as s_k = right - left in {-1, 0, +1}. By default only
`stage_cat == "test"` trials are kept (the leading 90/10 block is orientation).
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .run_config import PULSE_INTERVAL, T_MAX


P_MAX = int(float(T_MAX) / float(PULSE_INTERVAL))


# ---------------------------------------------------------------------------
# stage_cat derivation + whole-file cache
# ---------------------------------------------------------------------------

def _is_9010(pl, pr) -> bool:
    """True if this trial is a 90/10 orientation difficulty."""
    try:
        vals = sorted([round(float(pl), 3), round(float(pr), 3)])
    except (TypeError, ValueError):
        return False
    return vals == [0.1, 0.9]


def derive_stage_cat(df: pd.DataFrame) -> pd.Series:
    """`training` for the leading contiguous 90/10 block, `test` thereafter (one subject, in order)."""
    out = []
    in_training = True
    for pl, pr in zip(df["probflashleft"], df["probflashright"]):
        if in_training and _is_9010(pl, pr):
            out.append("training")
        else:
            in_training = False
            out.append("test")
    return pd.Series(out, index=df.index, dtype=object)


_HUMAN_CACHE: dict[tuple, pd.DataFrame] = {}


def _load_human_frame(csv_path: str) -> pd.DataFrame:
    """Read and cache the human rows of a trials file, keyed on (realpath, size, mtime)."""
    resolved = os.path.realpath(os.path.abspath(os.path.expanduser(csv_path)))
    st = os.stat(resolved)
    key = (resolved, st.st_size, st.st_mtime)
    hit = _HUMAN_CACHE.get(key)
    if hit is not None:
        return hit
    df = pd.read_csv(
        resolved,
        compression="infer",
        dtype={"flashes_left": str, "flashes_right": str},
        low_memory=False,
    )
    df = df[df["specie"] == "Human"].copy()
    _HUMAN_CACHE.clear()
    _HUMAN_CACHE[key] = df
    return df


def _flash_string_to_human_pulses(
    flashes_left: str,
    flashes_right: str,
    rt: float,
    pulse_interval: float = float(PULSE_INTERVAL),
    p_max: int = P_MAX,
) -> np.ndarray:
    """Encode one human trial as a (p_max,) array of signed pulses.

    s_k = right_flash_k - left_flash_k, in {-1, 0, +1}. Bins beyond the
    presented stimulus length or beyond the subject's RT are set to 0.
    """
    n_shown = min(len(flashes_left), len(flashes_right), p_max)
    n_perceived = min(math.floor(rt / pulse_interval), n_shown)

    pulses = np.zeros(p_max, dtype=np.float32)
    for k in range(n_perceived):
        L = 1 if flashes_left[k] == "1" else 0
        R = 1 if flashes_right[k] == "1" else 0
        pulses[k] = float(R - L)
    return pulses


def load_human_sessions(
    csv_path: str,
    subject: str,
    *,
    log_rt: bool = True,
    pulse_interval: float = float(PULSE_INTERVAL),
    p_max: int = P_MAX,
    autoregressive: bool = False,
    test_only: bool = True,
    drop_omissions: bool = True,
    min_trials: int = 30,
) -> tuple[list[Tensor], list[dict]]:
    """Load one human subject into `(sessions, meta)`.

    sessions: a single (1, T*trial_dim) float32 tensor (visits are concatenated).
    Per-trial features: [log_rt, choice, prev_choice_signed, prev_outcome_signed, s_1..p_max]
    with AR (trial_dim = 4 + p_max), else [log_rt, choice, s_1..p_max].
    """
    df_all = _load_human_frame(csv_path)
    df = df_all[df_all["name"] == subject].copy()
    if len(df) == 0:
        raise ValueError(f"No human trials found for subject={subject!r}")

    # With `session_id`, each visit is cleaned separately and the AR history resets per visit.
    if "session_id" in df.columns:
        order = (df.groupby("session_id", sort=False)["session_datetime"].min()
                 .sort_values(kind="mergesort").index)
        parts = [df[df["session_id"] == s] for s in order]
    else:
        parts = [df]

    cleaned = []
    for part in parts:
        # stable sort keeps file order for ties / missing `trial`
        part = part.sort_values("trial", kind="mergesort", na_position="last").reset_index(drop=True)

        if "stage_cat" not in part.columns or part["stage_cat"].isna().all():
            part["stage_cat"] = derive_stage_cat(part)

        if test_only:
            part = part[part["stage_cat"] == "test"]
        if drop_omissions:
            part = part[part["outcome"] != "omission"]
        part = part.dropna(subset=["rt", "choice", "correct_side", "flashes_left", "flashes_right"])
        part = part.assign(_session_start=False).reset_index(drop=True)
        if len(part):
            part.loc[0, "_session_start"] = True
        cleaned.append(part)
    n_sessions = sum(len(p) > 0 for p in cleaned)
    df = pd.concat(cleaned, ignore_index=True)

    if len(df) < min_trials:
        cap_str = "all"
        return [], []

    trial_dim = (4 if autoregressive else 2) + p_max
    T = len(df)
    x = np.zeros((T, trial_dim), dtype=np.float32)

    prev_choice_signed = 0.0
    prev_outcome_signed = 0.0

    for i, row in df.iterrows():
        if row["_session_start"]:
            prev_choice_signed = 0.0
            prev_outcome_signed = 0.0
        rt = float(row["rt"])
        choice = row["choice"]
        fl = str(row["flashes_left"])
        fr = str(row["flashes_right"])

        rt_stored = math.log(max(rt, 1e-6)) if log_rt else rt
        choice_val = 1.0 if choice == "right" else 0.0

        pulses = _flash_string_to_human_pulses(fl, fr, rt, pulse_interval, p_max)

        x[i, 0] = rt_stored
        x[i, 1] = choice_val
        if autoregressive:
            x[i, 2] = prev_choice_signed
            x[i, 3] = prev_outcome_signed
            x[i, 4:] = pulses
            this_choice_signed = 1.0 if choice == "right" else -1.0
            correct = (choice == row["correct_side"])
            this_outcome_signed = 1.0 if correct else -1.0
            prev_choice_signed = this_choice_signed
            prev_outcome_signed = this_outcome_signed
        else:
            x[i, 2:] = pulses

    x_flat = torch.from_numpy(x).reshape(1, -1)
    acc = float((df["choice"] == df["correct_side"]).mean())
    meta = [{
        "subject": subject,
        "n_trials": T,
        "n_sessions": n_sessions,
        "accuracy": acc,
        "rt_median": float(df["rt"].median()),
        "stage_cat": "test" if test_only else "all",
    }]
    print(
        f"Loaded {T} test trials for human {subject}  "
        f"acc={acc:.3f}  median_rt={df['rt'].median():.2f}s  "
        f"{'AR' if autoregressive else 'non-AR'}  trial_dim={trial_dim}"
    )
    return [x_flat], meta


def load_human_sessions_compare(
    csv_path: str,
    animal: str,
    stage: str = "test",
    *,
    log_rt: bool = True,
    seed: int = 0,
    autoregressive: bool = False,
):
    """Adapter with the common loader signature; `stage` and `seed` are unused, `animal` is the subject."""
    return load_human_sessions(
        csv_path, subject=animal, log_rt=log_rt, autoregressive=autoregressive,
    )
