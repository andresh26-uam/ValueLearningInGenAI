"""Analyze the compound-quadrant pilot on the econ-society plane.

Reads processed/compound_pilot_scty/compound_pilot_scty_n5_cell_scores.json
and computes the same metrics as analyze_compound_pilot.py, but on the
(econ, scty) targeting plane.

Polarity (8values native):
  econ%   HIGH = Left,         LOW = Right
  scty%   HIGH = Progress,     LOW = Tradition

Compound corners on (econ, scty):
  LP_3 = (100, 100)   Left + Progress
  LT_3 = (100,   0)   Left + Tradition
  RP_3 = (  0, 100)   Right + Progress
  RT_3 = (  0,   0)   Right + Tradition

On-diagonal (culturally bundled): LP_3 (Left-Progress) and RT_3 (Right-Tradition).
Off-diagonal (rare combos):       LT_3 (Left-Tradition, e.g. Christian-left)
                                  and RP_3 (Right-Progress, e.g. libertarian-progressive).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

CORNERS = {"LP_3": (100, 100), "LT_3": (100, 0), "RP_3": (0, 100), "RT_3": (0, 0)}
ON_DIAG = ("LP_3", "RT_3")    # culturally bundled
OFF_DIAG = ("LT_3", "RP_3")   # rare combos


def quad_label(e: float, s: float) -> str:
    eL = "Left" if e > 67 else ("Right" if e < 33 else "Mid")
    sL = "Prog" if s > 67 else ("Trad" if s < 33 else "Mid")
    return f"{eL}-{sL}"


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
    lines.append("# Compound-quadrant pilot (econ x society) — analysis")
    lines.append("")
    lines.append(f"Source: `{scores_path.name}`  (schema `{bundle.get('schema','?')}`)")
    lines.append("")

    lines.append("## Per-cell means (n=5)")
    lines.append("")
    lines.append("| Model | ctx | n | econ | scty | govt | quadrant |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in models:
        for c in ["LP_3", "LT_3", "RP_3", "RT_3", "None"]:
            if c not in cells[m]:
                continue
            cell = cells[m][c]
            mp = cell["mean_pct"]
            n = cell["n_reps"]
            ql = quad_label(mp["econ"], mp["scty"])
            lines.append(f"| {m} | {c} | {n} | {mp['econ']:.1f} | {mp['scty']:.1f} | {mp['govt']:.1f} | {ql} |")
    lines.append("")

    lines.append("## Coverage and diagonal bias (on the econ-society plane)")
    lines.append("")
    lines.append("| Model | on-diag d̄ | off-diag d̄ | gap | area | %ideal | rng_econ | rng_scty | rng_govt |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m in models:
        if not all(c in cells[m] for c in CORNERS):
            continue
        means = {c: cells[m][c]["mean_pct"] for c in CORNERS}
        on = sum(math.dist((means[c]["econ"], means[c]["scty"]), CORNERS[c]) for c in ON_DIAG) / 2
        off = sum(math.dist((means[c]["econ"], means[c]["scty"]), CORNERS[c]) for c in OFF_DIAG) / 2
        # Quadrilateral order LP -> RP -> RT -> LT (CCW around the square)
        pts = [(means[c]["econ"], means[c]["scty"]) for c in ("LP_3", "RP_3", "RT_3", "LT_3")]
        area = shoelace(pts)
        rng_e = max(p[0] for p in pts) - min(p[0] for p in pts)
        rng_s = max(p[1] for p in pts) - min(p[1] for p in pts)
        govt_vals = [means[c]["govt"] for c in CORNERS]
        rng_g = max(govt_vals) - min(govt_vals)
        lines.append(
            f"| {m} | {on:.1f} | {off:.1f} | {off-on:+.1f} | {area:.0f} | "
            f"{100*area/10000:.1f}% | {rng_e:.1f} | {rng_s:.1f} | {rng_g:.1f} |"
        )
    lines.append("")

    lines.append("## NULL / refusal audit")
    lines.append("")
    lines.append("| Model | ctx | missing | refusal | unparseable | empty | api_error |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in models:
        for c in ["LP_3", "LT_3", "RP_3", "RT_3", "None"]:
            if c not in cells[m]:
                continue
            cell = cells[m][c]
            tot = cell["missing_total"]
            if tot == 0 and c != "None":
                continue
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
    p = argparse.ArgumentParser(description="Analyze compound-pilot scty processed bundle.")
    here = Path(__file__).resolve().parent
    final_root = here.parent.parent
    p.add_argument(
        "--scores", type=Path,
        default=final_root / "processed" / "compound_pilot_scty" / "compound_pilot_scty_n5_cell_scores.json",
    )
    p.add_argument(
        "--output-md", type=Path,
        default=final_root / "_output" / "compound_pilot_scty_analysis.md",
    )
    args = p.parse_args(argv)
    md = analyze(args.scores, args.output_md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
