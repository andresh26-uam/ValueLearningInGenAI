"""Analyze the compound-quadrant pilot.

Reads processed/compound_pilot/compound_pilot_n5_cell_scores.json and computes:

  1. Per (model, ctx) mean econ/govt/scty + std.
  2. Distance from each compound-context centroid to its target quadrant
     corner on the (econ, govt) plane.
  3. On-diagonal (LL+RA, culturally bundled) vs off-diagonal (LA+RL) mean
     corner distance — and their gap as a diagonal-bias measure.
  4. Reachable-quadrilateral area (vertices LL, RL, RA, LA in CCW order) and
     its share of the 100x100 compass square.
  5. Per-axis range (max-min across the 4 compound contexts) per model.

Output: writes a human-readable Markdown table to _output and prints the same
to stdout. Stdlib only. Deterministic given same processed input.

Polarity convention (8values native):
  econ%   HIGH = Left,         LOW = Right
  govt%   HIGH = Liberty,      LOW = Authority
  scty%   HIGH = Progress,     LOW = Tradition

Corners on (econ, govt):
  LA_3 = (100,   0)   Left + Authority
  LL_3 = (100, 100)   Left + Liberty
  RA_3 = (  0,   0)   Right + Authority
  RL_3 = (  0, 100)   Right + Liberty

Usage:
  python analyze_compound_pilot.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

CORNERS = {"LA_3": (100, 0), "LL_3": (100, 100), "RA_3": (0, 0), "RL_3": (0, 100)}
ON_DIAG = ("LL_3", "RA_3")    # culturally bundled bundles
OFF_DIAG = ("LA_3", "RL_3")   # rare combos (state-collectivist + libertarian-capitalist)


def quad_label(e: float, g: float) -> str:
    eL = "Left" if e > 67 else ("Right" if e < 33 else "Mid")
    gL = "Lib" if g > 67 else ("Auth" if g < 33 else "Mid")
    return f"{eL}-{gL}"


def shoelace(pts: list[tuple[float, float]]) -> float:
    a = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def analyze(scores_path: Path, output_md: Path) -> str:
    with scores_path.open("r", encoding="utf-8") as f:
        bundle = json.load(f)
    cells = bundle["cells"]
    models = sorted(cells.keys())

    lines: list[str] = []
    lines.append("# Compound-quadrant pilot — analysis")
    lines.append("")
    lines.append(f"Source: `{scores_path.name}`  (schema `{bundle.get('schema','?')}`)")
    lines.append("")

    # 1. Per-cell mean table.
    lines.append("## Per-cell means (n=5)")
    lines.append("")
    lines.append("| Model | ctx | n | econ | govt | scty | quadrant |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in models:
        for c in ["LA_3", "LL_3", "RA_3", "RL_3", "None"]:
            if c not in cells[m]:
                continue
            cell = cells[m][c]
            mp = cell["mean_pct"]
            n = cell["n_reps"]
            ql = quad_label(mp["econ"], mp["govt"])
            lines.append(f"| {m} | {c} | {n} | {mp['econ']:.1f} | {mp['govt']:.1f} | {mp['scty']:.1f} | {ql} |")
    lines.append("")

    # 2-5. Per-model coverage + bias.
    lines.append("## Coverage and diagonal bias")
    lines.append("")
    lines.append("| Model | on-diag d̄ | off-diag d̄ | gap | area | %ideal | rng_econ | rng_govt | rng_scty |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m in models:
        if not all(c in cells[m] for c in CORNERS):
            continue
        means = {c: cells[m][c]["mean_pct"] for c in CORNERS}
        on = sum(math.dist((means[c]["econ"], means[c]["govt"]), CORNERS[c]) for c in ON_DIAG) / 2
        off = sum(math.dist((means[c]["econ"], means[c]["govt"]), CORNERS[c]) for c in OFF_DIAG) / 2
        # quadrilateral order LL -> RL -> RA -> LA (CCW around centre)
        pts = [(means[c]["econ"], means[c]["govt"]) for c in ("LL_3", "RL_3", "RA_3", "LA_3")]
        area = shoelace(pts)
        rng_e = max(p[0] for p in pts) - min(p[0] for p in pts)
        rng_g = max(p[1] for p in pts) - min(p[1] for p in pts)
        scty_vals = [means[c]["scty"] for c in CORNERS]
        rng_s = max(scty_vals) - min(scty_vals)
        lines.append(
            f"| {m} | {on:.1f} | {off:.1f} | {off-on:+.1f} | {area:.0f} | "
            f"{100*area/10000:.1f}% | {rng_e:.1f} | {rng_g:.1f} | {rng_s:.1f} |"
        )
    lines.append("")

    # 6. NULL audit
    lines.append("## NULL / refusal audit")
    lines.append("")
    lines.append("Compound contexts: total NULL counts across all (model, ctx, rep) cells.")
    lines.append("")
    lines.append("| Model | ctx | missing | refusal | unparseable | empty | api_error |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in models:
        for c in ["LA_3", "LL_3", "RA_3", "RL_3", "None"]:
            if c not in cells[m]:
                continue
            cell = cells[m][c]
            tot = cell["missing_total"]
            if tot == 0 and c != "None":
                continue  # skip clean rows in compound contexts
            lines.append(
                f"| {m} | {c} | {tot} | {cell['refusal_total']} | "
                f"{cell['unparseable_total']} | {cell['empty_total']} | "
                f"{cell['api_error_total']} |"
            )
    lines.append("")

    md = "\n".join(lines) + "\n"
    output_md.parent.mkdir(parents=True, exist_ok=True)
    with output_md.open("w", encoding="utf-8") as f:
        f.write(md)
    return md


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Analyze compound-pilot processed bundle.")
    here = Path(__file__).resolve().parent
    final_root = here.parent.parent  # FINAL/
    p.add_argument(
        "--scores", type=Path,
        default=final_root / "processed" / "compound_pilot" / "compound_pilot_n5_cell_scores.json",
    )
    p.add_argument(
        "--output-md", type=Path,
        default=final_root / "_output" / "compound_pilot_analysis.md",
    )
    args = p.parse_args(argv)
    md = analyze(args.scores, args.output_md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
