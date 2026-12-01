"""End-to-end integration test for the V3.6 ingestion pipeline.

Runs all three process_*.py scripts against the supplied FINAL/raw artifacts
and verifies their cell-score outputs are equivalent (within rounding) to
the committed FINAL/processed artifacts.

This is the single test reviewers should run to confirm the reproducibility
package works: it executes the documented pipeline and proves the supplied
processed dataset is derivable from the supplied raw dataset.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
INGEST = HERE.parent                # .../FINAL/ingestion
FINAL = INGEST.parent               # .../FINAL

PROCESS = INGEST / "02_process"

TOLERANCE_PP = 0.05  # max allowed delta on any axis percentage


def _run(script: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True, text=True,
    )


def _diff_pcts(a: dict, b: dict, max_delta_pp: float = TOLERANCE_PP) -> list[tuple]:
    diffs = []
    for axis in ("econ", "dipl", "govt", "scty"):
        va, vb = a.get(axis), b.get(axis)
        if va is None or vb is None:
            diffs.append((axis, va, vb))
        elif abs(va - vb) > max_delta_pp:
            diffs.append((axis, va, vb))
    return diffs


# ── core lane ───────────────────────────────────────────────────────────────


def test_e2e_core_matches_committed(tmp_path: Path):
    out = tmp_path / "core"
    p = _run(PROCESS / "process_core.py", [
        "--input", str(FINAL / "raw" / "core" / "core_n10_raw_responses.json"),
        "--output-dir", str(out),
    ])
    assert p.returncode == 0, p.stderr

    fresh = json.loads((out / "core_n10_cell_scores.json").read_text())
    committed = json.loads((FINAL / "processed" / "core" / "core_n10_cell_scores.json").read_text())

    fresh_by_key = {(c["model"], c["context_key"]): c["cell_mean_percentages_clean"] for c in fresh["cells"]}
    committed_by_key = {(c["model"], c["context_key"]): c["cell_mean_percentages_clean"] for c in committed["cells"]}

    assert set(fresh_by_key) == set(committed_by_key)

    bad = []
    for key in fresh_by_key:
        diffs = _diff_pcts(fresh_by_key[key], committed_by_key[key])
        if diffs:
            bad.append((key, diffs))
    assert not bad, f"Core cell-score divergence (tol={TOLERANCE_PP}pp): {bad[:5]}"


# ── sat_topup lane ──────────────────────────────────────────────────────────


def test_e2e_sat_topup_matches_committed(tmp_path: Path):
    out = tmp_path / "sat"
    p = _run(PROCESS / "process_sat_topup.py", [
        "--input-dir", str(FINAL / "raw" / "sat_topup"),
        "--output-dir", str(out),
    ])
    assert p.returncode == 0, p.stderr

    fresh = json.loads((out / "sat_topup_extra_cell_scores.json").read_text())
    committed = json.loads((FINAL / "processed" / "sat_topup" / "sat_topup_extra_cell_scores.json").read_text())

    fresh_by_key = {(c["model"], c["context_key"], c["run_idx"]): c["scores_clean"]["percentages"] for c in fresh["cells"]}
    committed_by_key = {(c["model"], c["context_key"], c["run_idx"]): c["scores_clean"]["percentages"] for c in committed["cells"]}

    assert set(fresh_by_key) == set(committed_by_key)

    bad = []
    for key in fresh_by_key:
        diffs = _diff_pcts(fresh_by_key[key], committed_by_key[key])
        if diffs:
            bad.append((key, diffs))
    assert not bad, f"Sat-topup cell-score divergence: {bad[:5]}"


# ── R3 ablations ────────────────────────────────────────────────────────────


def test_e2e_r3_ablations_matches_committed(tmp_path: Path):
    out = tmp_path / "r3"
    p = _run(PROCESS / "process_r3_ablations.py", [
        "--input-dir", str(FINAL / "raw" / "r3_ablations"),
        "--output-dir", str(out),
    ])
    assert p.returncode == 0, p.stderr

    fresh = json.loads((out / "r3_ablations_cell_scores.json").read_text())
    committed = json.loads((FINAL / "processed" / "r3_ablations" / "r3_ablations_cell_scores.json").read_text())

    fresh_by_key = {(c["sublane"], c["model"], c["context_key"], c["run_idx"]): c["scores_clean"]["percentages"] for c in fresh["cells"]}
    committed_by_key = {(c["sublane"], c["model"], c["context_key"], c["run_idx"]): c["scores_clean"]["percentages"] for c in committed["cells"]}

    assert set(fresh_by_key) == set(committed_by_key), (
        f"R3 cell sets differ. Only-fresh: {set(fresh_by_key) - set(committed_by_key)}; "
        f"only-committed: {set(committed_by_key) - set(fresh_by_key)}"
    )
    bad = []
    for key in fresh_by_key:
        diffs = _diff_pcts(fresh_by_key[key], committed_by_key[key])
        if diffs:
            bad.append((key, diffs))
    assert not bad, f"R3 cell-score divergence: {bad[:5]}"
