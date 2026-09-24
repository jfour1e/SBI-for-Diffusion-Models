"""Deprecated pass-through to `scripts/hierarchical_fit.py`."""
from __future__ import annotations

import os
import runpy
import sys


def _force_host_devices() -> None:
    """Set XLA_FLAGS host device count (must happen before jax is imported)."""
    chains = int(os.environ.get("NUM_CHAINS", "4"))
    slots = int(os.environ.get("NSLOTS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    n = int(os.environ.get("HOST_DEVICES", max(1, min(slots, chains))))
    if os.environ.get("CHAIN_METHOD", "parallel") == "parallel" and n > 1:
        xla = os.environ.get("XLA_FLAGS", "")
        if "xla_force_host_platform_device_count" not in xla:
            os.environ["XLA_FLAGS"] = (
                f"{xla} --xla_force_host_platform_device_count={n}").strip()


def main() -> None:
    _force_host_devices()
    print("[v2prior] DEPRECATED: spec.py now reads model_name from the stage-1 manifest; "
          "running scripts/hierarchical_fit.py unchanged.", flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    runpy.run_path(os.path.join(here, "hierarchical_fit.py"), run_name="__main__")


if __name__ == "__main__":
    sys.exit(main())
