"""Rewrite cohort corpus chunks from fp16/split storage to packed storage in place.

  python scripts/cohort_npe_repack.py CORPUS_DIR [--shard i/n] [--out DIR]

Each chunk is read, packed with `pack_x`, verified to unpack to the original features exactly,
written to a temp file beside the target and atomically renamed. Already-packed chunks are skipped.
--out writes to another directory instead of replacing in place (dry run).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sbi_for_diffusion_models.cohort_npe import is_packed, pack_x, unpack_x  # noqa: E402


def load_x(p) -> np.ndarray:
    if "x" in p:
        return np.asarray(p["x"], dtype=np.float32)
    return np.concatenate([np.asarray(p["x_rt"])[..., None].astype(np.float32),
                           np.asarray(p["x_int"]).astype(np.float32)], -1)


def repack(src: str, dst: str) -> tuple[int, int]:
    with np.load(src) as p:
        if is_packed(p):
            return 0, 0
        x = load_x(p)
        out = {k: p[k] for k in p.files if k not in ("x", "x_rt", "x_int")}
    out.update(pack_x(x))
    if not np.array_equal(unpack_x(out), x):
        raise RuntimeError(f"round trip mismatch for {src}")
    tmp = dst + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, dst)
    return os.path.getsize(src) if src != dst else 0, os.path.getsize(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus_dir")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    i, n = (int(s) for s in a.shard.split("/"))
    files = sorted(glob.glob(os.path.join(a.corpus_dir, "*.npz")))[i::n]
    done = skipped = 0
    for f in files:
        dst = os.path.join(a.out, os.path.basename(f)) if a.out else f
        if a.out:
            os.makedirs(a.out, exist_ok=True)
        before = os.path.getsize(f)
        _, after = repack(f, dst)
        if after == 0:
            skipped += 1
        else:
            done += 1
            print(f"{os.path.basename(f)}: {before/1e6:.1f} -> {after/1e6:.1f} MB", flush=True)
    print(f"shard {a.shard}: repacked {done}, skipped {skipped} of {len(files)}")


if __name__ == "__main__":
    main()
