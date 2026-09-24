"""Score several NPE checkpoints on one common test set simulated from real fitted theta.

The test theta are stage-1 posterior means; all models are scored on the same
simulated `x` with raw (not prior-normalised) RMSE, R^2, bias and calibration.
"""
from __future__ import annotations

import dataclasses
import os
import time
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from .data_simulator import (
    simulate_training_sessions,
    simulate_training_sessions_ar,
    trial_feature_dim,
)
from .mnpe import load_npe
from .model_specs import (
    prior_version_of,
    select_model,
    simulation_overrides_for,
)
from .models.rt_choice_model import max_num_pulses
from .priors import PARAM_KINDS
from .run_config import RUN_CONFIG_PARAMS

# ---------------------------------------------------------------------------
# where the real fitted theta live
# ---------------------------------------------------------------------------
# stage-1 fit tables; columns are the parameter names plus `<param>_sd`
REAL_THETA_SOURCES: dict[str, str] = {
    "human": "group_outputs_humans_final/all_subjects.csv",
    "marmoset": "group_outputs_ar_120k_anylen/all_animals_all_stages.csv",
}

# row unit, and the cluster column used by the cluster bootstrap
REAL_THETA_ROW_UNIT: dict[str, str] = {
    "human": "subject (one row per subject)",
    "marmoset": "(animal, stage) cell (animals repeat across rows)",
}
REAL_THETA_CLUSTER_COL: dict[str, str] = {
    "human": "subject",
    "marmoset": "animal",
}

PRESETS: dict[str, tuple[str, tuple[tuple[str, str, str], ...]]] = {
    "human_v1_v2": (
        "human",
        (
            ("v1", "lapse_noleak_ar_human",
             "models/npe_lapse_noleak_ar_human_mixed_100_090_080_070_060.pt"),
            ("v2", "lapse_noleak_ar_human_v2",
             "models_v2/npe_lapse_noleak_ar_human_v2_mixed_100_090_080_070_060.pt"),
        ),
    ),
    "marmoset_v1_v2": (
        "marmoset",
        (
            ("v1", "lapse_noleak_ar",
             "models/npe_lapse_noleak_ar_mixed_100_090_080_070_060.pt"),
            ("v2", "lapse_noleak_ar_v2",
             "models_v2/npe_lapse_noleak_ar_v2_mixed_100_090_080_070_060.pt"),
        ),
    ),
}

_SUPPORT_EPS = 1e-4


# ---------------------------------------------------------------------------
# models under test
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ModelUnderTest:
    """One checkpoint to score, with the registry name needed to rebuild it."""

    label: str
    model_name: str
    checkpoint: str

    @classmethod
    def parse(cls, spec: str) -> "ModelUnderTest":
        """Parse ``LABEL:MODEL_NAME:/path/to/ckpt.pt``."""
        parts = spec.split(":", 2)
        if len(parts) != 3 or not all(p.strip() for p in parts):
            raise ValueError(
                f"--model {spec!r} must be LABEL:MODEL_NAME:CHECKPOINT_PATH "
                f"(e.g. v2:lapse_noleak_ar_v2:models_v2/npe_....pt)"
            )
        return cls(parts[0].strip(), parts[1].strip(), parts[2].strip())


# ---------------------------------------------------------------------------
# task signature -- the refusal check
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class TaskSignature:
    """Simulated-task settings that must match across the models being compared."""

    param_names: tuple[str, ...]
    num_trials: int
    P: int
    autoregressive: bool
    simulator: str
    pulse_generator: str
    p_success_per_trial: str
    p_success_values: tuple[float, ...]
    mu_sensory: float
    t_max: float
    pulse_interval: float


def _fn_name(fn: Optional[Callable]) -> str:
    return "default" if fn is None else getattr(fn, "__name__", repr(fn))


def task_signature(model: ModelUnderTest, saved_cfg) -> tuple[TaskSignature, dict]:
    """Build the task signature and simulation overrides for `model`.

    Checks the override `num_trials_per_session` against the checkpoint's NUM_TRIALS_OBS.
    """
    sim_fn, _prior, param_names, _tag, ar = select_model(model.model_name)
    overrides = simulation_overrides_for(model.model_name)

    T_ckpt = int(saved_cfg.NUM_TRIALS_OBS)
    T_override = overrides.get("num_trials_per_session")
    if T_override is not None and int(T_override) != T_ckpt:
        raise ValueError(
            f"[{model.label}] model {model.model_name!r} expects "
            f"{int(T_override)} trials/session but its checkpoint was trained "
            f"with NUM_TRIALS_OBS={T_ckpt}. Refusing to guess."
        )

    saved_ar = bool(getattr(saved_cfg, "AUTOREGRESSIVE", False))
    if saved_ar != bool(ar):
        raise ValueError(
            f"[{model.label}] model {model.model_name!r} implies ar={ar} but its "
            f"checkpoint was trained with AUTOREGRESSIVE={saved_ar}."
        )

    sig = TaskSignature(
        param_names=tuple(param_names),
        num_trials=T_ckpt,
        P=int(max_num_pulses()),
        autoregressive=bool(ar),
        simulator=_fn_name(sim_fn),
        pulse_generator=_fn_name(overrides.get("pulse_generator_fn")),
        p_success_per_trial=_fn_name(overrides.get("p_success_per_trial_fn")),
        p_success_values=tuple(
            float(v) for v in getattr(
                saved_cfg, "P_SUCCESS_TRAIN_VALUES", (float(saved_cfg.P_SUCCESS),)
            )
        ),
        mu_sensory=float(saved_cfg.MU_SENSORY),
        t_max=float(getattr(saved_cfg, "T_MAX", RUN_CONFIG_PARAMS.T_MAX)),
        pulse_interval=float(
            getattr(saved_cfg, "PULSE_INTERVAL", RUN_CONFIG_PARAMS.PULSE_INTERVAL)
        ),
    )
    return sig, overrides


def assert_comparable(signatures: dict[str, TaskSignature]) -> TaskSignature:
    """Return the shared signature; raise ValueError if the models' tasks differ."""
    if len(signatures) < 2:
        raise ValueError("need at least two models to compare")

    labels = list(signatures)
    ref_label, ref = labels[0], signatures[labels[0]]
    problems: list[str] = []
    for label in labels[1:]:
        other = signatures[label]
        for field in dataclasses.fields(TaskSignature):
            a = getattr(ref, field.name)
            b = getattr(other, field.name)
            if a != b:
                problems.append(f"  {field.name}: [{ref_label}] {a}  vs  [{label}] {b}")

    if problems:
        headline = "REFUSING to compare: the models do not share a task."
        if any(p.strip().startswith("num_trials:") for p in problems):
            headline += (
                "\nTrials per session DIFFER -- each posterior would be "
                "conditioning on a different amount of data, so the comparison "
                "would measure the task, not the network. Compare within a "
                "species/task, or retrain to a common T."
            )
        raise ValueError(headline + "\n" + "\n".join(problems))

    return ref


# ---------------------------------------------------------------------------
# real theta
# ---------------------------------------------------------------------------

def clip_to_support(theta: np.ndarray, param_names: Sequence[str]) -> np.ndarray:
    """Clip into each parameter's prior support (sigmoid -> (0,1), exp -> (0,inf))."""
    out = np.array(theta, dtype=np.float32, copy=True)
    for j, name in enumerate(param_names):
        kind = PARAM_KINDS.get(name, "identity")
        if kind == "sigmoid":
            out[:, j] = np.clip(out[:, j], _SUPPORT_EPS, 1.0 - _SUPPORT_EPS)
        elif kind == "exp":
            out[:, j] = np.clip(out[:, j], _SUPPORT_EPS, None)
    return out


@dataclasses.dataclass
class RealTheta:
    """Pinned test-set theta plus the fitted SDs and cluster ids that go with it."""

    theta: np.ndarray            # (N, D) posterior means from the stage-1 fits
    theta_sd: Optional[np.ndarray]  # (N, D) posterior SDs, or None if unavailable
    param_names: tuple[str, ...]
    source: str
    cluster: Optional[np.ndarray]   # (N,) cluster id per row (animal / subject)
    cluster_col: Optional[str]
    n_dropped_nan: int
    n_clipped: int

    @property
    def n(self) -> int:
        return int(self.theta.shape[0])

    @property
    def n_clusters(self) -> Optional[int]:
        return None if self.cluster is None else int(len(np.unique(self.cluster)))


def load_real_theta(
    csv_path: str,
    param_names: Sequence[str],
    *,
    cluster_col: Optional[str] = None,
    max_rows: Optional[int] = None,
    row_seed: int = 0,
) -> RealTheta:
    """Load fitted theta for the test set; drops rows with NaN and clips into the support."""
    names = tuple(param_names)
    df = pd.read_csv(csv_path)

    missing = [p for p in names if p not in df.columns]
    if missing:
        raise ValueError(
            f"{csv_path} has no column(s) {missing}; it does not hold fits for "
            f"parameters {list(names)}"
        )

    n_before = len(df)
    df = df.dropna(subset=list(names)).reset_index(drop=True)
    n_dropped = n_before - len(df)
    if len(df) == 0:
        raise ValueError(f"{csv_path}: no rows left after dropping NaN {list(names)}")

    if max_rows is not None and 0 < int(max_rows) < len(df):
        rng = np.random.default_rng(int(row_seed))
        keep = np.sort(rng.choice(len(df), size=int(max_rows), replace=False))
        df = df.iloc[keep].reset_index(drop=True)

    raw = df[list(names)].to_numpy(np.float32)
    theta = clip_to_support(raw, names)
    n_clipped = int((theta != raw).sum())

    sd_cols = [f"{p}_sd" for p in names]
    theta_sd = None
    if all(c in df.columns for c in sd_cols):
        sd = df[sd_cols].to_numpy(np.float32)
        if np.isfinite(sd).all():
            theta_sd = sd

    cluster = None
    if cluster_col and cluster_col in df.columns:
        cluster = df[cluster_col].astype(str).to_numpy()
    else:
        cluster_col = None

    return RealTheta(
        theta=theta,
        theta_sd=theta_sd,
        param_names=names,
        source=os.path.abspath(csv_path),
        cluster=cluster,
        cluster_col=cluster_col,
        n_dropped_nan=int(n_dropped),
        n_clipped=n_clipped,
    )


def jitter_theta(
    theta: np.ndarray,
    theta_sd: np.ndarray,
    param_names: Sequence[str],
    *,
    seed: int,
    scale: float = 1.0,
) -> np.ndarray:
    """theta + scale * fitted_posterior_SD * N(0,1), clipped into the support."""
    rng = np.random.default_rng(int(seed))
    noise = rng.standard_normal(size=theta.shape).astype(np.float32)
    return clip_to_support(theta + float(scale) * theta_sd * noise, param_names)


# ---------------------------------------------------------------------------
# simulate the common test set
# ---------------------------------------------------------------------------

@torch.no_grad()
def simulate_common_test_set(
    *,
    theta: np.ndarray,
    prior_theta,
    simulate_batch_fn: Callable,
    signature: TaskSignature,
    overrides: dict,
    log_rt: bool,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """Simulate `x` for `theta` in a single call; returns (N, T * trial_dim) on CPU."""
    session_fn = (
        simulate_training_sessions_ar
        if signature.autoregressive
        else simulate_training_sessions
    )
    extra = {}
    if overrides.get("pulse_generator_fn") is not None:
        extra["pulse_generator_fn"] = overrides["pulse_generator_fn"]
    if overrides.get("p_success_per_trial_fn") is not None:
        extra["p_success_per_trial_fn"] = overrides["p_success_per_trial_fn"]

    theta_t = torch.as_tensor(theta, dtype=torch.float32, device=device)

    torch.manual_seed(int(seed))
    _theta_out, x = session_fn(
        prior_theta,
        num_sessions=int(theta_t.shape[0]),
        num_trials=int(signature.num_trials),
        simulate_batch_fn=simulate_batch_fn,
        device=device,
        mu_sensory=float(signature.mu_sensory),
        p_success=list(signature.p_success_values),
        P=int(signature.P),
        log_rt=bool(log_rt),
        seed=int(seed),
        theta=theta_t,
        warn_on_timeouts=False,
        **extra,
    )

    expected = int(signature.num_trials) * trial_feature_dim(
        int(signature.P), ar=signature.autoregressive
    )
    if int(x.shape[1]) != expected:
        raise RuntimeError(f"x dim {int(x.shape[1])} != expected {expected}")
    return x.detach().to("cpu", torch.float32)


@torch.no_grad()
def posterior_samples_for(
    checkpoint: str,
    *,
    prior_theta,
    x: torch.Tensor,
    n_samples: int,
    device: str,
    batch: int = 25,
    seed: int = 0,
) -> np.ndarray:
    """(N, S, D) draws from the checkpoint's density estimator (no prior-support rejection)."""
    de, _cfg = load_npe(checkpoint, prior_theta=prior_theta, device=device)
    dev = torch.device(device)
    torch.manual_seed(int(seed))
    out = []
    for i in range(0, int(x.shape[0]), int(batch)):
        xb = x[i: i + int(batch)].to(dev, torch.float32)
        s = de.sample((int(n_samples),), condition=xb)  # (S, b, D)
        out.append(s.detach().to("cpu", torch.float32).permute(1, 0, 2))
    return torch.cat(out, 0).numpy()


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def point_metrics(
    theta_true: np.ndarray,
    post_mean: np.ndarray,
    param_names: Sequence[str],
) -> pd.DataFrame:
    """Per-parameter R^2, raw RMSE, MAE and bias (mean(estimate - truth)) of the posterior mean."""
    theta_true = np.asarray(theta_true, dtype=np.float64)
    post_mean = np.asarray(post_mean, dtype=np.float64)
    if theta_true.shape != post_mean.shape:
        raise ValueError(
            f"shape mismatch: theta_true {theta_true.shape} vs post_mean {post_mean.shape}"
        )

    rows = []
    for j, name in enumerate(param_names):
        t, m = theta_true[:, j], post_mean[:, j]
        resid = m - t
        mse = float((resid ** 2).mean())
        var = float(t.var())
        rows.append(dict(
            param=name,
            r2=(1.0 - mse / var) if var > 0 else float("nan"),
            rmse=float(np.sqrt(mse)),
            mae=float(np.abs(resid).mean()),
            bias=float(resid.mean()),
        ))
    return pd.DataFrame(rows)


def calibration_metrics(
    theta_true: np.ndarray,
    samples: np.ndarray,
    param_names: Sequence[str],
) -> pd.DataFrame:
    """Mean squared z-score, mean((truth - post_mean)^2 / post_var), plus 50%/90% CI coverage."""
    theta_true = np.asarray(theta_true, dtype=np.float64)
    samples = np.asarray(samples, dtype=np.float64)
    mean = samples.mean(axis=1)
    var = samples.var(axis=1, ddof=1)

    rows = []
    for j, name in enumerate(param_names):
        t = theta_true[:, j]
        resid = t - mean[:, j]
        lo50, hi50 = np.quantile(samples[:, :, j], [0.25, 0.75], axis=1)
        lo90, hi90 = np.quantile(samples[:, :, j], [0.05, 0.95], axis=1)
        rows.append(dict(
            param=name,
            mean_sq_z=float((resid ** 2 / np.maximum(var[:, j], 1e-30)).mean()),
            post_sd_mean=float(np.sqrt(var[:, j]).mean()),
            cover50=float(((t >= lo50) & (t <= hi50)).mean()),
            cover90=float(((t >= lo90) & (t <= hi90)).mean()),
        ))
    return pd.DataFrame(rows)


def recovery_metrics(
    theta_true: np.ndarray,
    samples: np.ndarray,
    param_names: Sequence[str],
) -> pd.DataFrame:
    """point_metrics + calibration_metrics, one row per parameter."""
    pm = point_metrics(theta_true, samples.mean(axis=1), param_names)
    cm = calibration_metrics(theta_true, samples, param_names)
    return pm.merge(cm, on="param")


def pct_error_reduction(rmse_ref: float, rmse_new: float) -> float:
    """% by which `rmse_new` beats `rmse_ref`. Positive = new model is better."""
    if not np.isfinite(rmse_ref) or rmse_ref <= 0:
        return float("nan")
    return 100.0 * (float(rmse_ref) - float(rmse_new)) / float(rmse_ref)


def pairwise_reduction(
    rmse_by_label: dict[str, dict[str, float]],
    param_names: Sequence[str],
) -> dict[str, dict[str, dict[str, float]]]:
    """{ref_label: {cand_label: {param: % reduction}}} for every ordered pair."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for ref in rmse_by_label:
        out[ref] = {}
        for cand in rmse_by_label:
            if cand == ref:
                continue
            out[ref][cand] = {
                p: pct_error_reduction(rmse_by_label[ref][p], rmse_by_label[cand][p])
                for p in param_names
            }
    return out


def cluster_bootstrap(
    theta_true: np.ndarray,
    post_mean_ref: np.ndarray,
    post_mean_cand: np.ndarray,
    param_names: Sequence[str],
    *,
    cluster: Optional[np.ndarray] = None,
    reps: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> pd.DataFrame:
    """Bootstrap CI on the % RMSE reduction, resampling clusters (rows if `cluster` is None).

    Residuals are reused; nothing is re-simulated.
    """
    theta_true = np.asarray(theta_true, dtype=np.float64)
    n = theta_true.shape[0]
    if cluster is None:
        groups = [np.array([i]) for i in range(n)]
    else:
        cluster = np.asarray(cluster)
        groups = [np.flatnonzero(cluster == c) for c in pd.unique(cluster)]

    rng = np.random.default_rng(int(seed))
    ra = np.asarray(post_mean_ref, dtype=np.float64) - theta_true
    rb = np.asarray(post_mean_cand, dtype=np.float64) - theta_true

    draws = np.full((int(reps), len(param_names)), np.nan)
    for b in range(int(reps)):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        ea = np.sqrt((ra[idx] ** 2).mean(axis=0))
        eb = np.sqrt((rb[idx] ** 2).mean(axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            draws[b] = 100.0 * (ea - eb) / ea

    alpha = (1.0 - float(ci)) / 2.0
    lo, hi = np.nanquantile(draws, [alpha, 1.0 - alpha], axis=0)
    point = np.array([
        pct_error_reduction(
            float(np.sqrt((ra[:, j] ** 2).mean())),
            float(np.sqrt((rb[:, j] ** 2).mean())),
        )
        for j in range(len(param_names))
    ])
    return pd.DataFrame(dict(
        param=list(param_names),
        pct_reduction=point,
        ci_lo=lo,
        ci_hi=hi,
        frac_reps_positive=(draws > 0).mean(axis=0),
        n_clusters=len(groups),
    ))


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def score_models_on_common_theta(
    models: Sequence[ModelUnderTest],
    theta: np.ndarray,
    *,
    post_samples: int = 400,
    seed: int = 7,
    device: str = "cpu",
    post_batch: int = 25,
    log_rt: Optional[bool] = None,
    verbose: bool = True,
) -> dict:
    """Simulate one common test set from `theta` and score every model on it.

    Returns a dict with the shared `signature`, the simulated `x`, and per-label
    `samples` / `post_mean` / `recovery`.
    """
    if len(models) < 2:
        raise ValueError("need at least two models to compare")
    labels = [m.label for m in models]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate --model labels: {labels}")

    dev = torch.device(device)

    priors, sigs, ovs, cfgs = {}, {}, {}, {}
    for m in models:
        if not os.path.exists(m.checkpoint):
            raise FileNotFoundError(f"[{m.label}] checkpoint not found: {m.checkpoint}")
        _sim, prior, _names, _tag, _ar = select_model(m.model_name)
        if hasattr(prior, "to"):
            prior.to(dev)
        saved_cfg = torch.load(m.checkpoint, map_location="cpu", weights_only=False)["config"]
        sig, ov = task_signature(m, saved_cfg)
        priors[m.label], sigs[m.label], ovs[m.label], cfgs[m.label] = prior, sig, ov, saved_cfg

    signature = assert_comparable(sigs)

    theta = np.asarray(theta, dtype=np.float32)
    if theta.ndim != 2 or theta.shape[1] != len(signature.param_names):
        raise ValueError(
            f"theta must be (N,{len(signature.param_names)}); got {theta.shape}"
        )

    ref = models[0]
    sim_fn, _p, _n, _t, _a = select_model(ref.model_name)
    if log_rt is None:
        log_rt = bool(getattr(cfgs[ref.label], "LOG_RT_MANUALLY", True))

    if verbose:
        print(f"  [sim] {theta.shape[0]} sessions x {signature.num_trials} trials "
              f"(seed={seed}) ...", flush=True)
    t0 = time.time()
    x = simulate_common_test_set(
        theta=theta,
        prior_theta=priors[ref.label],
        simulate_batch_fn=sim_fn,
        signature=signature,
        overrides=ovs[ref.label],
        log_rt=bool(log_rt),
        device=dev,
        seed=int(seed),
    )
    if verbose:
        print(f"  [sim] done in {time.time() - t0:.0f}s -> x {tuple(x.shape)}", flush=True)

    per_model = {}
    for m in models:
        if verbose:
            print(f"  [post] {m.label}: sampling {post_samples} draws ...", flush=True)
        t0 = time.time()
        samples = posterior_samples_for(
            m.checkpoint,
            prior_theta=priors[m.label],
            x=x,
            n_samples=int(post_samples),
            device=device,
            batch=int(post_batch),
            seed=int(seed) + 1,
        )
        rec = recovery_metrics(theta, samples, signature.param_names)
        per_model[m.label] = dict(
            model=m,
            prior_version=prior_version_of(m.model_name),
            samples=samples,
            post_mean=samples.mean(axis=1),
            recovery=rec,
        )
        if verbose:
            print(f"  [post] {m.label}: done in {time.time() - t0:.0f}s", flush=True)

    return dict(signature=signature, x=x, theta=theta, per_model=per_model,
                log_rt=bool(log_rt))
