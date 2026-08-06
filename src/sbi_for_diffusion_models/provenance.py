"""Input-file provenance and cohort assertions for fitting runs.

Why this module exists
----------------------
The 206-subject human fit in `group_outputs_humans/` was run against a `DATA_PATH` that
no longer exists, and its `manifest.json` recorded **no input path at all**. The cohort
turned out to be wrong (206 subjects instead of 111) and there was no way to tell from the
artifacts which file had been read. That error nearly reached a grant.

So: every fitting script records, for every input file it reads,

    resolved absolute path, byte size, mtime (epoch + ISO), and a SHA-256 content hash

and asserts its resulting per-group counts against an expected mapping, failing loudly
rather than proceeding. `file_provenance` and `assert_cohort` are the two entry points.

Hashing a 30 MB gzip costs ~0.1 s, and a 200 MB CSV ~1 s, which is nothing next to a fit.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os

__all__ = ["file_provenance", "assert_cohort", "cohort_counts", "CohortMismatch"]

_CHUNK = 1 << 20  # 1 MiB


class CohortMismatch(RuntimeError):
    """Raised when a run's realised cohort differs from what was expected."""


def sha256_file(path: str, chunk: int = _CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_provenance(path: str, *, role: str = "input", hash_file: bool = True) -> dict:
    """Record everything needed to identify the exact bytes a run consumed.

    Returns a JSON-serialisable dict. Raises FileNotFoundError if the path does not
    resolve — a missing input must stop the run, never be silently defaulted, which is
    precisely the failure mode that produced the wrong-cohort human fit.
    """
    resolved = os.path.realpath(os.path.abspath(os.path.expanduser(path)))
    if not os.path.exists(resolved):
        raise FileNotFoundError(
            f"{role} path does not exist: {path!r} (resolved to {resolved!r}). "
            "Refusing to run with an unrecorded input."
        )
    st = os.stat(resolved)
    rec = {
        "role": role,
        "path_given": str(path),
        "path_resolved": resolved,
        "size_bytes": int(st.st_size),
        "mtime_epoch": float(st.st_mtime),
        "mtime_iso": _dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
    }
    if hash_file:
        rec["sha256"] = sha256_file(resolved)
    return rec


def cohort_counts(labels) -> dict[str, int]:
    """Counts per label, as a plain sorted dict (stable across runs and JSON dumps)."""
    out: dict[str, int] = {}
    for g in labels:
        k = str(g)
        out[k] = out.get(k, 0) + 1
    return {k: out[k] for k in sorted(out)}


def assert_cohort(
    actual: dict[str, int],
    expected: dict[str, int] | None,
    *,
    what: str = "cohort",
    total: int | None = None,
) -> dict:
    """Fail loudly unless the realised per-group counts match `expected` exactly.

    `expected` of None skips the per-group check (but still records the counts and any
    `total` check), so a genuinely exploratory run is possible — it just cannot be mistaken
    for a verified one, because the manifest records `checked: false`.
    """
    actual = {str(k): int(v) for k, v in actual.items()}
    n = sum(actual.values())
    rec = {"counts": actual, "total": n, "expected": expected, "checked": expected is not None}

    problems = []
    if expected is not None:
        expected = {str(k): int(v) for k, v in expected.items()}
        for k in sorted(set(expected) | set(actual)):
            a, e = actual.get(k, 0), expected.get(k, 0)
            if a != e:
                problems.append(f"  {k}: got {a}, expected {e}")
        if total is not None and n != int(total):
            problems.append(f"  TOTAL: got {n}, expected {total}")
    elif total is not None and n != int(total):
        problems.append(f"  TOTAL: got {n}, expected {total}")

    if problems:
        raise CohortMismatch(
            f"{what} does not match the expected cohort:\n"
            + "\n".join(problems)
            + f"\n  got      = {json.dumps(actual, sort_keys=True)}"
            + f"\n  expected = {json.dumps(expected, sort_keys=True)}"
            + "\nRefusing to proceed. If the change is intended, update the expectation "
              "explicitly (EXPECT_GROUPS) rather than removing the check."
        )
    rec["passed"] = True
    return rec


def parse_expect_groups(s: str | None) -> dict[str, int] | None:
    """Parse `EXPECT_GROUPS` env syntax: `"ASD=71,TD=33,PMS=7"`. Empty/None -> None."""
    if not s or not s.strip():
        return None
    out: dict[str, int] = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"EXPECT_GROUPS entry {part!r} is not of the form NAME=COUNT")
        k, v = part.split("=", 1)
        out[k.strip()] = int(v)
    return out
