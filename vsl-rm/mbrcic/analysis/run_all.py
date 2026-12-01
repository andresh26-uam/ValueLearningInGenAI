"""Run the complete FINAL/analysis pipeline and capture all outputs.

Writes all artifacts under ../_output/:

  _output/
    SUMMARY.md            Top-level recap of every analysis script
    logs/                 One <script>.log per analysis run (stdout)
    figures/              Copy of analysis/figures/ (plots)

Usage:
    python run_all.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE / "scripts"
FINAL = HERE.parent
OUT_DIR = FINAL / "_output"
LOGS_DIR = OUT_DIR / "logs"
FIGS_OUT = OUT_DIR / "figures"

ANALYSIS_SCRIPTS = [
    "01_variance_decomposition.py",
    "02_dispersion_tiers.py",
    "03_saturation_test.py",
    # "04_directional_compliance.py",
    "05_mechanism_diagnostics.py",
    # "06_signed_axis_projection.py",
    "07_diagnostics.py",
    "08_adversarial_checks.py",
    "09_e1_length_control.py",
    "10_e2_temp_sanity.py",
    "11_e3_refusal_pilot.py",
    # "12_manifold_analysis.py",
    "13_null_sensitivity.py",
    "h3_variance_interaction.py",
]

VIZ_SCRIPTS = [
    # "viz_compass_2d.py",       # pruned — see SCRIPT_ARTIFACT_CROSSWALK.md
    # "viz_compound_pilot.py",   # pruned — see SCRIPT_ARTIFACT_CROSSWALK.md
    "viz_paper_figures.py",      # batch_steerability.png, batch_compass_2d.png
    "viz_appendix_grids.py",     # main_study_compass_grid.png, compound_pilot_compass_grid.png, compound_pilot_scty_compass_grid.png
    "viz_compound_pilot_scty.py",# compound_pilot_scty_compass.png
]


def run_script(name: str) -> tuple[int, str, str]:
    """Run one analysis script. Returns (rc, stdout, stderr)."""
    p = subprocess.run(
        [sys.executable, str(SCRIPTS / name)],
        capture_output=True,
        text=True,
        cwd=SCRIPTS,
    )
    return p.returncode, p.stdout, p.stderr


def main() -> int:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    LOGS_DIR.mkdir()
    FIGS_OUT.mkdir()

    started = datetime.utcnow().isoformat() + "Z"
    summary_rows: list[tuple[str, str, int]] = []
    failed: list[str] = []

    print(f"=== FINAL/analysis run_all — {started} ===")
    for s in ANALYSIS_SCRIPTS + VIZ_SCRIPTS:
        print(f"  running {s} ...", end=" ", flush=True)
        rc, stdout, stderr = run_script(s)
        logf = LOGS_DIR / f"{s}.log"
        logf.write_text(stdout + ("\n--- STDERR ---\n" + stderr if stderr else ""))
        status = "OK" if rc == 0 else f"FAIL(rc={rc})"
        print(status)
        # Summary: last meaningful line of stdout (truncated)
        last = next(
            (ln for ln in reversed(stdout.splitlines()) if ln.strip()), "(empty)"
        )
        summary_rows.append((s, last[:140], rc))
        if rc != 0:
            failed.append(s)

    # Copy figures from analysis/figures/ into _output/figures/
    fig_src = HERE / "figures"
    if fig_src.exists():
        for f in fig_src.iterdir():
            if f.is_file():
                shutil.copy2(f, FIGS_OUT / f.name)

    # Write SUMMARY.md
    lines = [
        f"# FINAL Analysis — Run Summary\n",
        f"Generated: {started}\n",
        f"Python: {sys.version.split()[0]}\n",
        f"Repo path: {FINAL}\n\n",
        "## Script outcomes\n\n",
        "| Script | RC | Final line |\n|---|---:|---|\n",
    ]
    for s, last, rc in summary_rows:
        lines.append(f"| `{s}` | {rc} | {last.replace('|', '\\|')} |\n")
    lines.append("\n")
    if failed:
        lines.append(f"## Failed scripts ({len(failed)})\n")
        for s in failed:
            lines.append(f"- `{s}` — see logs/{s}.log\n")
    else:
        lines.append("## All scripts succeeded.\n")
    lines.append("\n## Figures\n\n")
    for f in sorted(FIGS_OUT.iterdir()) if FIGS_OUT.exists() else []:
        lines.append(f"- `figures/{f.name}`\n")
    lines.append(
        "\n## Logs\n\nAll per-script stdout/stderr is preserved under `logs/`.\n"
    )
    (OUT_DIR / "SUMMARY.md").write_text("".join(lines))

    print(f"\nWROTE {OUT_DIR}")
    print(f"  SUMMARY.md  (table of script outcomes)")
    print(f"  logs/       ({len(summary_rows)} per-script logs)")
    print(
        f"  figures/    ({len(list(FIGS_OUT.iterdir())) if FIGS_OUT.exists() else 0} files)"
    )
    if failed:
        print(f"  ⚠  {len(failed)} script(s) failed: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
