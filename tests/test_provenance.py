"""Tests for input provenance, cohort gating, and the human `stage_cat` derivation.

These exist because the 206-subject human fit was run against a DATA_PATH that no longer
exists, recorded no input path in its manifest, and silently fitted the wrong cohort. Each
test below pins one of the properties that would have caught it.
"""
from __future__ import annotations

import hashlib
import json
import os

import pandas as pd
import pytest

from sbi_for_diffusion_models.provenance import (
    CohortMismatch, assert_cohort, cohort_counts, file_provenance, parse_expect_groups,
)
from sbi_for_diffusion_models.load_human import derive_stage_cat


# --------------------------------------------------------------------- file_provenance

def test_file_provenance_records_path_size_mtime_and_hash(tmp_path):
    p = tmp_path / "data.csv"
    p.write_bytes(b"name,group\na,TD\n")
    rec = file_provenance(str(p), role="trials_csv")

    assert rec["role"] == "trials_csv"
    assert rec["path_resolved"] == os.path.realpath(str(p))
    assert rec["size_bytes"] == p.stat().st_size
    assert rec["mtime_epoch"] == pytest.approx(p.stat().st_mtime)
    assert rec["mtime_iso"]
    assert rec["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    json.dumps(rec)  # must be manifest-serialisable


def test_file_provenance_hash_changes_with_content(tmp_path):
    p = tmp_path / "d.csv"
    p.write_bytes(b"one")
    h1 = file_provenance(str(p))["sha256"]
    p.write_bytes(b"two")
    assert file_provenance(str(p))["sha256"] != h1


def test_file_provenance_raises_on_missing_path(tmp_path):
    """The exact failure mode of the old DATA_PATH default: a path that does not exist."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        file_provenance(str(tmp_path / "ALLspecies_trials_combined.csv"))


# ------------------------------------------------------------------------ assert_cohort

def test_assert_cohort_passes_on_exact_match():
    rec = assert_cohort({"ASD": 71, "TD": 33, "PMS": 7}, {"TD": 33, "ASD": 71, "PMS": 7})
    assert rec["passed"] and rec["checked"] and rec["total"] == 111


def test_assert_cohort_rejects_the_wrong_human_cohort():
    """206 (145/51/10) must not pass a 111 (71/33/7) expectation."""
    with pytest.raises(CohortMismatch) as e:
        assert_cohort({"ASD": 145, "TD": 51, "PMS": 10},
                      {"ASD": 71, "TD": 33, "PMS": 7}, what="human roster")
    msg = str(e.value)
    assert "ASD: got 145, expected 71" in msg
    assert "PMS: got 10, expected 7" in msg


def test_assert_cohort_rejects_missing_and_extra_groups():
    with pytest.raises(CohortMismatch):
        assert_cohort({"ASD": 71, "TD": 33}, {"ASD": 71, "TD": 33, "PMS": 7})
    with pytest.raises(CohortMismatch):
        assert_cohort({"ASD": 71, "TD": 33, "PMS": 7, "ASD-Profound": 4},
                      {"ASD": 71, "TD": 33, "PMS": 7})


def test_assert_cohort_without_expectation_is_recorded_as_unchecked():
    rec = assert_cohort({"ASD": 145}, None)
    assert rec["checked"] is False and rec["counts"] == {"ASD": 145}


def test_assert_cohort_total_gate():
    with pytest.raises(CohortMismatch, match="TOTAL"):
        assert_cohort({"ASD": 71, "TD": 33, "PMS": 7}, None, total=206)


def test_cohort_counts_is_sorted_and_stable():
    c = cohort_counts(["TD", "ASD", "TD", "PMS", "ASD", "ASD"])
    assert c == {"ASD": 3, "PMS": 1, "TD": 2}
    assert list(c) == sorted(c)


def test_parse_expect_groups():
    assert parse_expect_groups("ASD=71,TD=33,PMS=7") == {"ASD": 71, "TD": 33, "PMS": 7}
    assert parse_expect_groups("") is None
    assert parse_expect_groups(None) is None
    with pytest.raises(ValueError):
        parse_expect_groups("ASD71")


# ------------------------------------------------------------------ stage_cat derivation

def _df(pairs):
    return pd.DataFrame({"probflashleft": [a for a, _ in pairs],
                         "probflashright": [b for _, b in pairs]})


def test_derive_stage_cat_leading_block_only():
    """Only the LEADING contiguous 90/10 run is training; later 90/10 trials are test."""
    d = _df([(0.9, 0.1), (0.1, 0.9), (0.7, 0.3), (0.9, 0.1), (0.6, 0.4)])
    assert list(derive_stage_cat(d)) == [
        "training", "training", "test", "test", "test"]


def test_derive_stage_cat_no_leading_block():
    d = _df([(0.7, 0.3), (0.9, 0.1)])
    assert list(derive_stage_cat(d)) == ["test", "test"]


def test_derive_stage_cat_all_training():
    d = _df([(0.9, 0.1)] * 3)
    assert list(derive_stage_cat(d)) == ["training"] * 3


def test_derive_stage_cat_tolerates_unparseable_difficulty():
    d = _df([(0.9, 0.1), (None, None), (0.9, 0.1)])
    assert list(derive_stage_cat(d)) == ["training", "test", "test"]


def test_derive_stage_cat_preserves_index():
    d = _df([(0.9, 0.1), (0.7, 0.3)])
    d.index = [10, 11]
    assert list(derive_stage_cat(d).index) == [10, 11]


# ------------------------------------------------- the derivation against ground truth

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_GT = os.path.join(_REPO, "new_humans_GEO305_GEO306_combined.csv")


@pytest.mark.skipif(not os.path.exists(_GT), reason="ground-truth stage_cat file absent")
def test_derived_stage_cat_matches_recorded_stage_cat():
    """`ALLspecies_trials_FINAL.csv.gz` has no `stage_cat`, so the loader derives it.

    Two subjects (GEO305 / GEO306) do have a recorded `stage_cat`. The derivation must
    reproduce it exactly, otherwise the human fits silently include orientation trials.
    """
    ref = pd.read_csv(_GT, low_memory=False)
    assert len(ref), "ground-truth file is empty"
    for name, g in ref.groupby("name"):
        g = g.sort_values("trial", kind="mergesort").reset_index(drop=True)
        assert list(derive_stage_cat(g)) == list(g["stage_cat"]), name
