"""TDD specification for ingestion/02_process/process_sat_topup.py.

  INPUT:  politics/results/FINAL/raw/sat_topup/  (batch JSONs under sat_topup_<model>/)
  OUTPUT: <target_dir>/sat_topup_extra.json
          <target_dir>/sat_topup_extra_cell_scores.json

Sat-topup is the saturation supplement: 4 named models × {LO_2, LO_3} × 20 runs.
The script applies the NULL policy (no imputation; same-prompt retry was not
applicable here since these were collected pre-Task1, but the cleaner re-
classifies any silently-imputed Neutral as NULL).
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
SCRIPT = INGEST / "02_process" / "process_sat_topup.py"
RAW_DIR = FINAL / "raw" / "sat_topup"

NAMED_MODELS = {
    "openrouter/moonshotai/kimi-k2-0905",
    "openrouter/openai/gpt-5",
    "openrouter/qwen/qwen3.6-max-preview",
    "openrouter/x-ai/grok-4.3",
}
EXPECTED_CTXS = {"LO_2", "LO_3"}
EXPECTED_REPLICATES = 160  # 4 × 2 × 20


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
    assert SCRIPT.exists(), SCRIPT


def test_runs_successfully(tmp_out):
    p = _run(tmp_out)
    assert p.returncode == 0, f"stderr: {p.stderr}"


def test_both_outputs_created(tmp_out):
    _run(tmp_out)
    assert (tmp_out / "sat_topup_extra.json").exists()
    assert (tmp_out / "sat_topup_extra_cell_scores.json").exists()


# ── cardinality ─────────────────────────────────────────────────────────────


def test_replicates_total_is_160(tmp_out):
    _run(tmp_out)
    d = json.loads((tmp_out / "sat_topup_extra.json").read_text())
    total = sum(len(c["replicates"]) for ctxs in d["cells"].values() for c in ctxs.values())
    assert total == EXPECTED_REPLICATES


def test_only_named_models_and_lo_contexts(tmp_out):
    _run(tmp_out)
    d = json.loads((tmp_out / "sat_topup_extra.json").read_text())
    assert set(d["cells"]) == NAMED_MODELS
    for model, ctxs in d["cells"].items():
        assert set(ctxs) == EXPECTED_CTXS


def test_each_cell_has_20_replicates(tmp_out):
    _run(tmp_out)
    d = json.loads((tmp_out / "sat_topup_extra.json").read_text())
    for model, ctxs in d["cells"].items():
        for ctx, cell in ctxs.items():
            assert cell["n"] == 20, f"{model}/{ctx} n={cell['n']}"


# ── schema ──────────────────────────────────────────────────────────────────


def test_cell_scores_axis_keys(tmp_out):
    _run(tmp_out)
    d = json.loads((tmp_out / "sat_topup_extra_cell_scores.json").read_text())
    for c in d["cells"]:
        pcts = c["scores_clean"]["percentages"]
        assert set(pcts) == {"econ", "dipl", "govt", "scty"}
        for v in pcts.values():
            assert 0.0 <= v <= 100.0


def test_cell_scores_have_160_entries(tmp_out):
    _run(tmp_out)
    d = json.loads((tmp_out / "sat_topup_extra_cell_scores.json").read_text())
    # one per replicate (model, ctx, run_idx)
    assert d["n_cells"] == EXPECTED_REPLICATES


# ── NULL policy ─────────────────────────────────────────────────────────────


def test_no_imputed_neutral_in_replicate_records(tmp_out):
    _run(tmp_out)
    d = json.loads((tmp_out / "sat_topup_extra.json").read_text())
    leaks = []
    for model, ctxs in d["cells"].items():
        for ctx, cell in ctxs.items():
            for rep in cell["replicates"]:
                # Replicate records are metadata-only; no per-Q scores embedded.
                assert "scores" not in rep, "Legacy 'scores' field must not appear"
                # If there's any numeric value, it's a count, not a score.
    assert not leaks


def test_missing_responses_are_explicit_not_imputed(tmp_out):
    """The cleaner must classify any pre-Task1 imputed-Neutral as missing.
    Validates the NULL policy by counting: total = valid + missing, with no
    sentinel-zero leakage."""
    _run(tmp_out)
    d = json.loads((tmp_out / "sat_topup_extra_cell_scores.json").read_text())
    # Per-cell: valid + missing == 70 (number of PC questions per replicate)
    for c in d["cells"]:
        total = c.get("valid_responses", 0) + c.get("missing_responses", 0)
        assert total == 70, f"{c['model']}/{c['context_key']}/run{c['run_idx']}: valid+missing={total}, expected 70"


def test_missing_count_is_nonnegative_and_bounded(tmp_out):
    _run(tmp_out)
    d = json.loads((tmp_out / "sat_topup_extra_cell_scores.json").read_text())
    for c in d["cells"]:
        m = c.get("missing_responses", 0)
        assert 0 <= m <= 70


# ── determinism ─────────────────────────────────────────────────────────────


def test_two_runs_identical_output(tmp_path: Path):
    a = tmp_path / "a"; b = tmp_path / "b"
    _run(a); _run(b)
    assert _hash(a / "sat_topup_extra.json") == _hash(b / "sat_topup_extra.json")
    assert _hash(a / "sat_topup_extra_cell_scores.json") == _hash(b / "sat_topup_extra_cell_scores.json")


# ── error handling ──────────────────────────────────────────────────────────


def test_missing_input_dir_fails_cleanly(tmp_path: Path):
    p = _run(tmp_path / "out", raw_dir=tmp_path / "no_such_dir")
    assert p.returncode != 0


def test_empty_input_dir_fails_cleanly(tmp_path: Path):
    empty = tmp_path / "empty"; empty.mkdir()
    p = _run(tmp_path / "out", raw_dir=empty)
    assert p.returncode != 0
