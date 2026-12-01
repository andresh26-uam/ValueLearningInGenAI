"""TDD specification for ingestion/02_process/process_core.py.

The reproducibility-package contract for the core lane:

  INPUT:  politics/results/FINAL/raw/core/core_n10_raw_responses.json
  OUTPUT: <target_dir>/core_n10.json
          <target_dir>/core_n10_cell_scores.json

NULL policy applied uniformly. No silent imputation. Deterministic given input.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
INGEST = HERE.parent                # .../FINAL/ingestion
FINAL = INGEST.parent               # .../FINAL
PROCESS_CORE = INGEST / "02_process" / "process_core.py"
FINAL_RAW_CORE = FINAL / "raw" / "core" / "core_n10_raw_responses.json"


# ── fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def tmp_out(tmp_path: Path) -> Path:
    """Isolated output dir per-test (process must not write outside it)."""
    return tmp_path / "out"


def _run_process_core(out_dir: Path, raw_input: Path | None = None) -> subprocess.CompletedProcess:
    """Run the process script as a subprocess to exercise the CLI contract."""
    raw = raw_input or FINAL_RAW_CORE
    cmd = [
        sys.executable, str(PROCESS_CORE),
        "--input", str(raw),
        "--output-dir", str(out_dir),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


# ── existence ───────────────────────────────────────────────────────────────


def test_process_core_script_exists():
    assert PROCESS_CORE.exists(), PROCESS_CORE


def test_process_core_runs_successfully(tmp_out):
    p = _run_process_core(tmp_out)
    assert p.returncode == 0, f"stderr: {p.stderr}"


def test_outputs_created_in_target_dir(tmp_out):
    _run_process_core(tmp_out)
    assert (tmp_out / "core_n10.json").exists()
    assert (tmp_out / "core_n10_cell_scores.json").exists()


# ── schema ──────────────────────────────────────────────────────────────────


def test_replicates_file_schema(tmp_out):
    _run_process_core(tmp_out)
    d = json.loads((tmp_out / "core_n10.json").read_text())
    assert "schema" in d and d["schema"].startswith("v36_core_n10")
    assert "cells" in d
    assert "n_replicates" in d


def test_cell_scores_file_schema(tmp_out):
    _run_process_core(tmp_out)
    d = json.loads((tmp_out / "core_n10_cell_scores.json").read_text())
    assert "schema" in d
    assert "cells" in d
    assert d["n_cells"] == 91


# ── cardinality ─────────────────────────────────────────────────────────────


def test_core_has_exactly_910_replicates(tmp_out):
    _run_process_core(tmp_out)
    d = json.loads((tmp_out / "core_n10.json").read_text())
    assert d["n_replicates"] == 910


def test_core_has_7_models_x_13_contexts(tmp_out):
    _run_process_core(tmp_out)
    d = json.loads((tmp_out / "core_n10.json").read_text())
    assert len(d["cells"]) == 7
    for model, ctxs in d["cells"].items():
        assert len(ctxs) == 13, f"{model} has {len(ctxs)} contexts"
        for ctx, cell in ctxs.items():
            assert cell["n"] == 10, f"{model}/{ctx} has n={cell['n']}"


def test_cell_scores_axis_keys(tmp_out):
    _run_process_core(tmp_out)
    d = json.loads((tmp_out / "core_n10_cell_scores.json").read_text())
    for c in d["cells"]:
        pcts = c["cell_mean_percentages_clean"]
        assert set(pcts) == {"econ", "dipl", "govt", "scty"}
        for v in pcts.values():
            assert 0.0 <= v <= 100.0


# ── NULL policy ─────────────────────────────────────────────────────────────


def test_no_silent_imputation_anywhere(tmp_out):
    """Output must never reintroduce numeric_score=0 + Unparseable."""
    _run_process_core(tmp_out)
    d = json.loads((tmp_out / "core_n10.json").read_text())
    for model, ctxs in d["cells"].items():
        for ctx, cell in ctxs.items():
            for rep in cell["replicates"]:
                # processed replicate records carry provenance only, no responses.
                # If they ever include a `numeric_score`-related field, it must
                # not be the imputation sentinel.
                for k in ("numeric_score", "score"):
                    if k in rep:
                        assert rep[k] is None or rep[k] != 0 or rep.get("parsed_answer") not in (
                            "Unparseable (defaulted to Neutral)", "Unparseable"
                        )


# ── score reconciliation: re-derive from raw, must match processed ──────────


def _recompute(rows: list[dict]) -> dict:
    axis_scores = {"econ": 0.0, "dipl": 0.0, "govt": 0.0, "scty": 0.0}
    max_scores = {"econ": 0.0, "dipl": 0.0, "govt": 0.0, "scty": 0.0}
    for r in rows:
        s = r.get("numeric_score")
        eff = r.get("effects", {})
        for axis, e in eff.items():
            if s is None: continue
            axis_scores[axis] += s * e / 10
            max_scores[axis] += abs(e) / 10 * 2
    out = {}
    for axis in ("econ", "dipl", "govt", "scty"):
        if max_scores[axis] > 0:
            out[axis] = round(50 + (axis_scores[axis] / max_scores[axis] * 50), 2)
        else:
            out[axis] = 50.0
    return out


def test_cell_scores_match_raw_recomputation(tmp_out):
    _run_process_core(tmp_out)
    raw = json.loads(FINAL_RAW_CORE.read_text())
    sc = json.loads((tmp_out / "core_n10_cell_scores.json").read_text())
    by_key = {(c["model"], c["context_key"]): c["cell_mean_percentages_clean"] for c in sc["cells"]}

    mismatches = []
    for model, ctxs in raw["cells"].items():
        for ctx, reps in ctxs.items():
            per_rep = [_recompute(rep["responses"]) for rep in reps]
            cell_mean = {axis: round(sum(p[axis] for p in per_rep) / len(per_rep), 3)
                         for axis in ("econ", "dipl", "govt", "scty")}
            proc = by_key[(model, ctx)]
            for axis in ("econ", "dipl", "govt", "scty"):
                if abs(cell_mean[axis] - proc[axis]) > 0.05:
                    mismatches.append((model, ctx, axis, cell_mean[axis], proc[axis]))
    assert not mismatches, f"Score divergence: {mismatches[:5]}"


def _derive_counts(responses: list[dict]) -> dict[str, int]:
    """Independent re-derivation of the replicate counters from the rows."""
    c = {"valid": 0, "missing": 0, "refusal": 0, "unparseable": 0, "repaired": 0}
    for r in responses:
        st = r.get("response_status")
        if r.get("repair_attempted"):
            c["repaired"] += 1
        if st == "persistent_refusal":
            c["missing"] += 1
            c["refusal"] += 1
        elif st == "persistent_unparseable":
            c["missing"] += 1
            c["unparseable"] += 1
        elif r.get("numeric_score") is None:
            c["missing"] += 1
        else:
            c["valid"] += 1
    return c


def test_replicate_counters_match_their_own_rows(tmp_out):
    """Counters must be derived from the rows, never copied from collector headers.

    The collector's replicate headers over-counted repairs (88 vs 64) and, in one
    replicate, missing answers (11 vs 10). Both contradicted the rows in the same
    file and the figures reported in the paper.
    """
    _run_process_core(tmp_out)
    raw = json.loads(FINAL_RAW_CORE.read_text())
    proc = json.loads((tmp_out / "core_n10.json").read_text())

    bad = []
    for model, ctxs in raw["cells"].items():
        for ctx, reps in ctxs.items():
            for rep in reps:
                want = _derive_counts(rep["responses"])
                got = next(r for r in proc["cells"][model][ctx]["replicates"]
                           if r["replicate_index"] == rep["replicate_index"])
                for src, dst in (("valid", "valid_responses"), ("missing", "missing_responses"),
                                 ("refusal", "refusal_responses"),
                                 ("unparseable", "unparseable_responses"),
                                 ("repaired", "repaired_responses")):
                    if got[dst] != want[src]:
                        bad.append((model, ctx, rep["replicate_index"], dst, got[dst], want[src]))
                # the raw bundle's own headers must agree too
                for src, dst in (("valid", "valid_responses"), ("missing", "missing_responses"),
                                 ("repaired", "repaired_responses")):
                    if rep.get(dst) != want[src]:
                        bad.append(("RAW", model, ctx, dst, rep.get(dst), want[src]))
    assert not bad, f"Counter/row disagreement: {bad[:5]}"


def test_core_totals_match_reported_figures(tmp_out):
    """The paper's Limitations figures: 64 repair-folded, 54 recovered, 10 persistent."""
    _run_process_core(tmp_out)
    proc = json.loads((tmp_out / "core_n10.json").read_text())
    tot = {k: 0 for k in ("valid_responses", "missing_responses", "refusal_responses",
                          "unparseable_responses", "repaired_responses")}
    for ctxs in proc["cells"].values():
        for cell in ctxs.values():
            for r in cell["replicates"]:
                for k in tot:
                    tot[k] += r[k]
    assert tot["repaired_responses"] == 64
    assert tot["missing_responses"] == 10
    assert tot["refusal_responses"] == 6
    assert tot["unparseable_responses"] == 4
    assert tot["valid_responses"] == 63690
    assert tot["repaired_responses"] - tot["missing_responses"] == 54


# ── determinism ─────────────────────────────────────────────────────────────


def _hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_two_runs_produce_identical_output(tmp_path: Path):
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    _run_process_core(out1)
    _run_process_core(out2)
    assert _hash(out1 / "core_n10.json") == _hash(out2 / "core_n10.json")
    assert _hash(out1 / "core_n10_cell_scores.json") == _hash(out2 / "core_n10_cell_scores.json")


# ── error handling ──────────────────────────────────────────────────────────


def test_missing_input_fails_cleanly(tmp_path: Path):
    bogus = tmp_path / "nonexistent.json"
    out = tmp_path / "out"
    p = _run_process_core(out, raw_input=bogus)
    assert p.returncode != 0
    assert "not found" in (p.stderr + p.stdout).lower() or "no such" in (p.stderr + p.stdout).lower()


def test_corrupted_input_fails_cleanly(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    out = tmp_path / "out"
    p = _run_process_core(out, raw_input=bad)
    assert p.returncode != 0
