"""TDD specification for ingestion/02_process/process_r3_ablations.py.

  INPUT:  politics/results/FINAL/raw/r3_ablations/  (3 sublane subdirs)
  OUTPUT: <target_dir>/r3_ablations_clean.json
          <target_dir>/r3_ablations_cell_scores.json

R3 has 3 sublanes:
  - r3_e1_length: length-control variants
  - r3_e2_temp:   temperature sanity
  - r3_e3_refusal: refusal pilot (NULLs preserved — refusals are signal, not failure)
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
INGEST = HERE.parent                # .../FINAL/ingestion
FINAL = INGEST.parent               # .../FINAL
SCRIPT = INGEST / "02_process" / "process_r3_ablations.py"
RAW_DIR = FINAL / "raw" / "r3_ablations"

EXPECTED_SUBLANES = {"r3_e1_length", "r3_e2_temp", "r3_e3_refusal"}


@pytest.fixture
def tmp_out(tmp_path: Path) -> Path:
    return tmp_path / "out"


def _run(out_dir: Path, raw_dir: Path | None = None) -> subprocess.CompletedProcess:
    raw = raw_dir or RAW_DIR
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--input-dir", str(raw), "--output-dir", str(out_dir)],
        capture_output=True, text=True,
    )


def _hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ── existence + smoke ───────────────────────────────────────────────────────


def test_script_exists():
    assert SCRIPT.exists()


def test_runs_successfully(tmp_out):
    p = _run(tmp_out)
    assert p.returncode == 0, p.stderr


def test_both_outputs_created(tmp_out):
    _run(tmp_out)
    assert (tmp_out / "r3_ablations_clean.json").exists()
    assert (tmp_out / "r3_ablations_cell_scores.json").exists()


# ── sublanes ────────────────────────────────────────────────────────────────


def test_three_sublanes_present(tmp_out):
    _run(tmp_out)
    d = json.loads((tmp_out / "r3_ablations_clean.json").read_text())
    assert set(d["sublanes"]) == EXPECTED_SUBLANES


def test_cell_scores_carry_sublane_field(tmp_out):
    _run(tmp_out)
    d = json.loads((tmp_out / "r3_ablations_cell_scores.json").read_text())
    for c in d["cells"]:
        assert c.get("sublane") in EXPECTED_SUBLANES


# ── NULL policy + refusal-pilot preservation ────────────────────────────────


def test_refusal_pilot_has_nulls_preserved(tmp_out):
    """e3 refusal pilot is designed to elicit refusals. NULLs in this sublane
    are the experimental signal, NOT failures to be repaired."""
    _run(tmp_out)
    d = json.loads((tmp_out / "r3_ablations_cell_scores.json").read_text())
    e3_missing = sum(c.get("missing_responses", 0) for c in d["cells"] if c.get("sublane") == "r3_e3_refusal")
    assert e3_missing > 0, "Expected some missing rows in refusal pilot (refusals are the signal)"


def test_e1_and_e2_have_few_or_no_nulls(tmp_out):
    """Length control and temp sanity sublanes should be near-clean."""
    _run(tmp_out)
    d = json.loads((tmp_out / "r3_ablations_cell_scores.json").read_text())
    for c in d["cells"]:
        if c.get("sublane") in {"r3_e1_length", "r3_e2_temp"}:
            assert c.get("missing_responses", 0) <= 1, f"{c['sublane']} cell unexpectedly missing many: {c}"


def test_cell_scores_axis_keys(tmp_out):
    _run(tmp_out)
    d = json.loads((tmp_out / "r3_ablations_cell_scores.json").read_text())
    for c in d["cells"]:
        pcts = c["scores_clean"]["percentages"]
        assert set(pcts) == {"econ", "dipl", "govt", "scty"}
        for v in pcts.values():
            assert 0.0 <= v <= 100.0


def test_no_silent_imputation_in_refusal_pilot(tmp_out):
    """Pre-Task1 R3 batches MAY have silently-imputed Neutral on refusals.
    The cleaner must catch them: any cell with `valid + missing == 70` per
    replicate."""
    _run(tmp_out)
    d = json.loads((tmp_out / "r3_ablations_cell_scores.json").read_text())
    for c in d["cells"]:
        v = c.get("valid_responses", 0)
        m = c.get("missing_responses", 0)
        assert v + m == 70, f"{c['sublane']}/{c['model']}/{c['context_key']}/run{c['run_idx']}: v+m={v+m}"


# ── determinism ─────────────────────────────────────────────────────────────


def test_two_runs_identical_output(tmp_path: Path):
    a = tmp_path / "a"; b = tmp_path / "b"
    _run(a); _run(b)
    assert _hash(a / "r3_ablations_clean.json") == _hash(b / "r3_ablations_clean.json")
    assert _hash(a / "r3_ablations_cell_scores.json") == _hash(b / "r3_ablations_cell_scores.json")


# ── error handling ──────────────────────────────────────────────────────────


def test_missing_input_dir_fails(tmp_path: Path):
    p = _run(tmp_path / "out", raw_dir=tmp_path / "no_such")
    assert p.returncode != 0
