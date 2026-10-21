"""Rewrite cohort corpus chunks to packed, compressed storage in place.

  python scripts/cohort_npe_repack.py CORPUS_DIR [--shard i/n] [--out DIR] [--no-compress] [--verify]

Each chunk is read, packed with `pack_x` (verified to unpack exactly) and written with
np.savez_compressed to a temp file beside the target, then atomically renamed. Chunks that are
already packed and compressed are skipped. --out writes to another directory instead (dry run). --verify only loads every chunk of the
shard and checks keys and cohort counts, exiting nonzero on any unreadable file.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sbi_for_diffusion_models.cohort_npe import is_packed, pack_x, unpack_x  # noqa: E402


def load_x(p) -> np.ndarray:
    if "x" in p:
        return np.asarray(p["x"], dtype=np.float32)
    return np.concatenate([np.asarray(p["x_rt"])[..., None].astype(np.float32),
                           np.asarray(p["x_int"]).astype(np.float32)], -1)


def is_compressed(path: str) -> bool:
    with zipfile.ZipFile(path) as z:
        return all(i.compress_type != zipfile.ZIP_STORED for i in z.infolist())


def repack(src: str, dst: str, compress: bool = True) -> tuple[int, int]:
    with np.load(src) as p:
        packed = is_packed(p)
        if packed and (not compress or is_compressed(src)):
            return 0, 0
        if packed:
            out = {k: p[k] for k in p.files}
        else:
            x = load_x(p)
            out = {k: p[k] for k in p.files if k not in ("x", "x_rt", "x_int")}
            out.update(pack_x(x))
            if not np.array_equal(unpack_x(out), x):
                raise RuntimeError(f"round trip mismatch for {src}")
    tmp = dst + ".tmp.npz"
    (np.savez_compressed if compress else np.savez)(tmp, **out)
    with np.load(tmp) as q:
        if sorted(q.files) != sorted(out) or not all(np.array_equal(q[k], out[k]) for k in out):
            raise RuntimeError(f"written file does not match for {src}")
    os.replace(tmp, dst)
    return os.path.getsize(src) if src != dst else 0, os.path.getsize(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus_dir")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-compress", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    i, n = (int(s) for s in a.shard.split("/"))
    files = sorted(f for f in glob.glob(os.path.join(a.corpus_dir, "*.npz")) if not f.endswith(".tmp.npz"))[i::n]
    if a.verify:
        bad, keys = 0, None
        for f in files:
            try:
                with np.load(f) as p:
                    arrays = {k: p[k] for k in p.files}
                k = sorted(arrays)
                if keys is None:
                    keys = k
                if k != keys or len({v.shape[0] for v in arrays.values() if v.ndim >= 1 and v.shape[0] > 1}) > 1:
                    raise ValueError(f"keys {k} / inconsistent cohort counts")
            except Exception as e:
                bad += 1
                print(f"BAD {f}: {e}", flush=True)
        print(f"shard {a.shard}: verified {len(files) - bad} ok, {bad} bad")
        raise SystemExit(1 if bad else 0)
    done = skipped = 0
    for f in files:
        dst = os.path.join(a.out, os.path.basename(f)) if a.out else f
        if a.out:
            os.makedirs(a.out, exist_ok=True)
        before = os.path.getsize(f)
        _, after = repack(f, dst, compress=not a.no_compress)
        if after == 0:
            skipped += 1
        else:
            done += 1
            print(f"{os.path.basename(f)}: {before/1e6:.1f} -> {after/1e6:.1f} MB", flush=True)
    print(f"shard {a.shard}: repacked {done}, skipped {skipped} of {len(files)}")


if __name__ == "__main__":
    main()
