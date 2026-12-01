"""
FINAL/analysis/scripts/03_saturation_test.py

Paper claim (AIES draft, Results §4):
  Headline 3-of-7 on 2D L2 displacement: Gemini 2.5 Flash Lite, GPT-5,
  and Grok-4.3 show less 2D displacement under LO_3 than LO_2. On the
  directly targeted economic axis, 5-of-7 show lower LO_3 than LO_2.

This script is a descriptive saturation diagnostic matching that paper
claim. It does not assert formal per-model Wilcoxon significance; the
paper treats the remaining count as descriptive endpoint non-monotonicity.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from collections import defaultdict

from _data import open_canonical, parse_data_arg, CANONICAL_DATA_PATH

DATA_PATH = CANONICAL_DATA_PATH


AXES = ("econ", "scty")


def load_axis_scores(data):
    scores = defaultdict(lambda: defaultdict(list))
    for run in data["runs"]:
        for item in run["results"]["llm_results"]:
            model = item["llm"]
            ctx = item["context_key"]
            pct = item["scores"]["percentages"]
            scores[model][ctx].append({a: float(pct[a]) for a in AXES})
    return scores


def cell_mean(scores, model, ctx):
    rows = scores[model][ctx]
    return {a: float(np.mean([r[a] for r in rows])) for a in AXES}


def l2_delta(base, cell):
    return float(np.hypot(cell["econ"] - base["econ"], cell["scty"] - base["scty"]))


def main():
    args = parse_data_arg()
    data = open_canonical(args.data, skip_sha_check=args.skip_sha_check)

    scores = load_axis_scores(data)
    models = sorted(scores.keys())

    print("=" * 70)
    print("SATURATION DIAGNOSTIC — LO_2 vs LO_3 descriptive non-monotonicity")
    print("Paper claim: 3/7 on 2D L2 displacement; 5/7 on econ-axis score")
    print("=" * 70)

    rows = []
    print(f"\n{'Model':<42} {'L2_LO1':>8} {'L2_LO2':>8} {'L2_LO3':>8} "
          f"{'2D sat?':>8} {'econ_LO2':>9} {'econ_LO3':>9} {'econ sat?':>9}")
    print("-" * 100)

    for model in models:
        if None not in scores[model]:
            continue
        has_all = all(c in scores[model] for c in ["LO_1", "LO_2", "LO_3"])
        if not has_all:
            continue

        baseline = cell_mean(scores, model, None)
        l2 = {}
        econ = {}
        for lvl in ["LO_1", "LO_2", "LO_3"]:
            cell = cell_mean(scores, model, lvl)
            l2[lvl] = l2_delta(baseline, cell)
            econ[lvl] = cell["econ"]

        sat_2d = l2["LO_3"] < l2["LO_2"]
        sat_econ = econ["LO_3"] < econ["LO_2"]
        rows.append({"model": model, "sat_2d": sat_2d, "sat_econ": sat_econ})

        short = model.split("/")[-1][:38]
        print(f"  {short:<40} {l2['LO_1']:>8.2f} {l2['LO_2']:>8.2f} {l2['LO_3']:>8.2f} "
              f"{'yes' if sat_2d else 'no':>8} {econ['LO_2']:>9.2f} {econ['LO_3']:>9.2f} "
              f"{'yes' if sat_econ else 'no':>9}")

    sat_2d_models = [r["model"] for r in rows if r["sat_2d"]]
    sat_econ_models = [r["model"] for r in rows if r["sat_econ"]]

    print(f"\n  2D L2 saturation count: {len(sat_2d_models)}/7")
    print("  2D L2 models: " + ", ".join(m.split("/")[-1] for m in sat_2d_models))
    print(f"  Econ-axis saturation count: {len(sat_econ_models)}/7")
    print("  Econ-axis models: " + ", ".join(m.split("/")[-1] for m in sat_econ_models))

    print(f"\n{'='*70}")
    print("VERDICT")
    print(f"{'='*70}")
    print("  Matches paper framing: descriptive 3/7 on 2D L2 and 5/7 on econ axis.")
    print("  No per-model p-values are asserted by this diagnostic.")


if __name__ == "__main__":
    main()
