"""Benchmark the cost of ONE log-density + gradient evaluation of the three-level model.

NUTS wall time = (number of gradient evals the sampler chooses) x (cost per eval). The first
factor is sampler/geometry-determined and identical on any backend; the second is pure
compute. So comparing per-gradient cost across CPU and GPU is the fair, fast way to decide
whether a GPU port is worth it — far better than timing a short MCMC run, whose step size
has not adapted and which therefore takes misleadingly shallow trees.

Loads `hierarchical/model.py` standalone (it imports only jax/numpy/numpyro) so this runs in
a JAX-CUDA venv that has no torch/sbi installed.

    .venv/bin/python           scripts/scc/bench_grad.py     # CPU
    .venv-jaxgpu/bin/python    scripts/scc/bench_grad.py     # GPU
"""
from __future__ import annotations

import importlib.util
import os
import time

import numpy as np
import pandas as pd

N_EVAL = int(os.environ.get("N_EVAL", "50"))
POP_DIST = os.environ.get("POP_DIST", "student_t")
UNITS_CSV = os.environ.get("UNITS_CSV", "hierarchical/marmoset/stage1_units.csv")

# Prior for lapse_noleak_ar in unconstrained space. Hardcoded ONLY here, because pulling it
# from model_specs would require torch/sbi, which the GPU venv deliberately does not have.
# Timing does not depend on these values, only on shapes.
PRIOR_LOC = np.array([0.0, 0.0, 1.0, 0.0, -3.0, 0.0, 0.0])
PRIOR_SCALE = np.array([0.5, 0.5, 0.35, 1.5, 0.7, 0.25, 0.25])


def load_model_module():
    p = "src/sbi_for_diffusion_models/hierarchical/model.py"
    spec = importlib.util.spec_from_file_location("hmodel", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build_design():
    """Real index structure from stage 1; SYNTHETIC S_obs (timing depends on shape only)."""
    df = pd.read_csv(UNITS_CSV)
    animals = sorted(df.animal.unique())
    groups = ["WT", "Shank3"]
    stages = sorted(df.stage.unique())
    a_idx = df.animal.map({a: i for i, a in enumerate(animals)}).to_numpy(np.int32)
    s_idx = df.stage.map({s: i for i, s in enumerate(stages)}).to_numpy(np.int32)
    ag = (df.groupby("animal").group.first()
            .reindex(animals).map({g: i for i, g in enumerate(groups)}).to_numpy(np.int32))
    X = df[["engaged"]].to_numpy(np.float64)
    n, D = len(df), len(PRIOR_LOC)

    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, D, D)) * 0.15
    S = np.einsum("nij,nkj->nik", A, A) + np.eye(D) * 0.05
    m = PRIOR_LOC + 0.3 * PRIOR_SCALE * rng.standard_normal((n, D))
    return dict(m_obs=m, S_obs=S, animal_idx=a_idx, animal_group_idx=ag,
                stage_idx=s_idx, covariates=X, n_groups=len(groups),
                n_animals=len(animals), n_stages=len(stages))


def main():
    import jax
    from numpyro.infer.util import initialize_model

    hm = load_model_module()
    d = build_design()
    print(f"backend={jax.default_backend()}  devices={jax.devices()}")
    print(f"design: {d['m_obs'].shape[0]} sessions, {d['n_animals']} animals, "
          f"{d['n_stages']} stages, D={d['m_obs'].shape[1]}, pop_dist={POP_DIST}")

    args = (d["m_obs"], d["S_obs"], d["animal_idx"], d["animal_group_idx"],
            d["stage_idx"], d["covariates"], d["n_groups"], d["n_animals"],
            d["n_stages"], PRIOR_LOC, PRIOR_SCALE)
    kwargs = dict(pop_dist=POP_DIST)

    init = initialize_model(jax.random.PRNGKey(0), hm.three_level_model,
                            model_args=args, model_kwargs=kwargs)
    params = init.param_info.z
    n_latent = sum(int(np.prod(np.shape(v))) for v in params.values())
    print(f"latent dimension: {n_latent}")
    print("  " + ", ".join(f"{k}:{int(np.prod(np.shape(v)))}" for k, v in params.items()))

    pot = init.potential_fn
    grad_fn = jax.jit(jax.grad(pot))

    t0 = time.time()
    g = grad_fn(params)
    jax.block_until_ready(g)
    compile_s = time.time() - t0
    print(f"compile: {compile_s:.1f}s")

    t0 = time.time()
    for _ in range(N_EVAL):
        g = grad_fn(params)
    jax.block_until_ready(g)
    el = time.time() - t0
    print(f"gradient: {el / N_EVAL * 1000:.2f} ms/eval  ({N_EVAL} evals in {el:.2f}s)")


if __name__ == "__main__":
    main()
