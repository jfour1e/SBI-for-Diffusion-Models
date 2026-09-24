"""Load the mouse pulse-task data into NPE-ready session tensors.

Expects SPECIES=mouse in run_config so PULSE_INTERVAL / T_MAX match the 10 Hz task.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .run_config import PULSE_INTERVAL, T_MAX

P_MAX = int(round(float(T_MAX) / float(PULSE_INTERVAL)))

# stage_cat -> intended p_success (probability a pulse points to the correct side)
STAGE_CAT_P_SUCCESS = {"100-0": 1.0, "90-10": 0.9, "80-20": 0.8}


def _flash_string_to_pulses(
    flashes_left: str,
    flashes_right: str,
    rt: float,
    pulse_interval: float = float(PULSE_INTERVAL),
    p_max: int = P_MAX,
) -> np.ndarray:
    """Encode one trial as a (p_max,) vector: +1 right only, -1 left only, else 0.

    Only the first floor(rt / pulse_interval) bins are filled.
    """
    n_shown = min(len(flashes_left), len(flashes_right), p_max)
    n_perceived = min(int(math.floor(rt / pulse_interval)), n_shown)

    pulses = np.zeros(p_max, dtype=np.float32)
    for k in range(n_perceived):
        left_flash = flashes_left[k] == "1"
        right_flash = flashes_right[k] == "1"
        if right_flash and not left_flash:
            pulses[k] = 1.0
        elif left_flash and not right_flash:
            pulses[k] = -1.0
    return pulses


def load_mouse_sessions(
    csv_path: str,
    animal: str,
    stage: str = "80-20",
    *,
    num_trials_per_session: int | None = None,
    log_rt: bool = True,
    pulse_interval: float = float(PULSE_INTERVAL),
    p_max: int = P_MAX,
    seed: int = 0,
    min_trials: int = 64,
    autoregressive: bool = False,
) -> tuple[list[Tensor], list[dict]]:
    """Load one mouse at one stage_cat ("100-0" | "90-10" | "80-20").

    Returns `(sessions, meta)`: a list of (1, T*trial_dim) float32 tensors, one per
    session, and a parallel list of per-session summary dicts. Per-trial features are
    [log_rt, choice, prev_choice_signed, prev_outcome_signed, s_1..p_max] if
    `autoregressive`, else [log_rt, choice, s_1..p_max].
    """
    rng = np.random.default_rng(seed)

    df = pd.read_csv(
        csv_path,
        compression="infer",
        dtype={"flashes_left": str, "flashes_right": str},
        low_memory=False,
    )
    df = df[(df["specie"] == "Mouse")
            & (df["name"] == animal)
            & (df["stage_cat"] == stage)].copy()

    if len(df) == 0:
        raise ValueError(
            f"No mouse trials for animal={animal!r}, stage_cat={stage!r}"
        )

    df = df.dropna(subset=["rt", "choice", "correct_side",
                           "flashes_left", "flashes_right"])

    trial_dim = (4 if autoregressive else 2) + p_max
    sessions: list[Tensor] = []
    session_meta: list[dict] = []

    sort_key = "trial_datetime" if "trial_datetime" in df.columns else "trial"

    for sess_dt, grp in df.groupby("session_datetime"):
        if sort_key in grp.columns:
            grp = grp.sort_values(sort_key)
        grp = grp.reset_index(drop=True)

        if len(grp) < min_trials:
            continue

        if num_trials_per_session is not None and len(grp) > num_trials_per_session:
            idx = rng.choice(len(grp), size=num_trials_per_session, replace=False)
            idx.sort()
            grp = grp.iloc[idx].reset_index(drop=True)

        T = len(grp)
        x = np.zeros((T, trial_dim), dtype=np.float32)

        prev_choice_signed = 0.0
        prev_outcome_signed = 0.0

        for i, row in grp.iterrows():
            rt = float(row["rt"])
            choice = row["choice"]
            fl = str(row["flashes_left"])
            fr = str(row["flashes_right"])

            rt_stored = math.log(max(rt, 1e-6)) if log_rt else rt
            choice_val = 1.0 if choice == "right" else 0.0

            pulses = _flash_string_to_pulses(
                fl, fr, rt, pulse_interval=pulse_interval, p_max=p_max,
            )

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

        x_flat = torch.from_numpy(x).reshape(1, -1)  # (1, T * trial_dim)

        acc = float((grp["choice"] == grp["correct_side"]).mean())
        sessions.append(x_flat)
        session_meta.append({
            "session_datetime": sess_dt,
            "n_trials": T,
            "accuracy": acc,
            "rt_median": float(grp["rt"].median()),
        })

    cap_str = str(num_trials_per_session) if num_trials_per_session is not None else "all"
    ar_str = " AR" if autoregressive else ""
    print(
        f"Loaded {len(sessions)} sessions for mouse {animal} ({stage}){ar_str}  "
        f"[T_per_session={cap_str}, P={p_max}, trial_dim={trial_dim}]"
    )
    return sessions, session_meta
