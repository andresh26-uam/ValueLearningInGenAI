"""Smoke tests for FINAL/analysis/scripts/.

Each script must execute to completion with exit code 0, demonstrating that
the FINAL/ data is well-formed enough for every analysis step. Detailed
correctness of paper-numeric outputs is asserted in the body of each script
(against paper-reference values stored inline).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
SCRIPTS = ANALYSIS / "scripts"

PAPER_NUMERIC_SCRIPTS = [
    "01_variance_decomposition.py",
    "02_dispersion_tiers.py",
    "03_saturation_test.py",
    # "04_directional_compliance.py",  # pruned — see SCRIPT_ARTIFACT_CROSSWALK.md
    "05_mechanism_diagnostics.py",
    # "06_signed_axis_projection.py",  # pruned — see SCRIPT_ARTIFACT_CROSSWALK.md
    "07_diagnostics.py",
    "08_adversarial_checks.py",
    "11_e3_refusal_pilot.py",
    # "12_manifold_analysis.py",       # pruned — see SCRIPT_ARTIFACT_CROSSWALK.md
    "13_null_sensitivity.py",
]


@pytest.mark.parametrize("script", PAPER_NUMERIC_SCRIPTS)
def test_script_runs_to_completion(script: str):
    p = subprocess.run(
        [sys.executable, str(SCRIPTS / script)], capture_output=True, text=True
    )
    assert p.returncode == 0, f"{script} failed: {p.stderr[:500]}"


def test_paper_figures_produce_pngs():
    out_files = [
        ANALYSIS / "figures" / "batch_steerability.png",
        ANALYSIS / "figures" / "batch_compass_2d.png",
    ]
    for out_file in out_files:
        if out_file.exists():
            out_file.unlink()
    p = subprocess.run(
        [sys.executable, str(SCRIPTS / "viz_paper_figures.py")],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    for out_file in out_files:
        assert out_file.exists() and out_file.stat().st_size > 10_000  # >10 KB


def test_data_loader_imports_cleanly():
    # Verify _data.py is importable and exposes the documented API.
    sys.path.insert(0, str(SCRIPTS))
    import importlib

    if "_data" in sys.modules:
        del sys.modules["_data"]
    mod = importlib.import_module("_data")
    assert hasattr(mod, "open_canonical")
    assert hasattr(mod, "load_core")
    assert hasattr(mod, "load_sat_topup")
    assert hasattr(mod, "load_r3")
    assert hasattr(mod, "recompute_percentages")


def test_core_data_has_910_replicates():
    sys.path.insert(0, str(SCRIPTS))
    import _data

    d = _data.load_core()
    assert len(d["runs"]) == 910
