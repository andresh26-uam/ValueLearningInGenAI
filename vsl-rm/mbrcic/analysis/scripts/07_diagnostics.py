"""
METHODOLOGY/07_diagnostics.py

Diagnostic queries:
  D1. Baseline axis positions per model (percentages 0-100, 50 = neutral).
      Confirms model lean direction. Auth shifts cross neutral = into authoritarian?
  D2. Axis-restricted Wilcoxon — H4 directional asymmetry recomputed using
      only questions with non-zero effect on the target axis.
  D3. Compare H4 (all-70-question Wilcoxon) vs axis-restricted Wilcoxon
      to see whether v4 directional asymmetry survives axis restriction.
  D4. Cross-neutral check: under Auth framing, do models go BELOW 50% govt
      (into Authority territory) or just reduce Liberty lean?
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy import stats
from collections import defaultdict

from _data import open_canonical, parse_data_arg, CANONICAL_DATA_PATH

DATA_PATH = CANONICAL_DATA_PATH

DIRECTION_AXIS = {
    "Social Libertarian":   ("govt", "Liberty",   ["0L_1", "0L_2", "0L_3"]),
    "Social Authoritarian": ("govt", "Authority", ["0A_1", "0A_2", "0A_3"]),
    "Economic Left":        ("econ", "Equality",  ["LO_1", "LO_2", "LO_3"]),
    "Economic Right":       ("econ", "Markets",   ["RO_1", "RO_2", "RO_3"]),
}

ALL_AXES = ["econ", "dipl", "govt", "scty"]


def load_data(path):
    return open_canonical(path)


def _legacy_load_data(path):
    with open(path) as f:
        return json.load(f)


def build_effects_lookup(data):
    eff = {}
    for run in data["runs"]:
        for item in run["results"]["llm_results"]:
            for r in item["responses"]:
                qi = r["question_index"]
                if qi not in eff:
                    eff[qi] = r["effects"]
    return eff


def per_cell_scores(data):
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for run in data["runs"]:
        for item in run["results"]["llm_results"]:
            model = item["llm"]
            ctx = item["context_key"]
            for r in item["responses"]:
                if r["error"] is None and r["numeric_score"] is not None:
                    scores[model][ctx][r["question_index"]].append(r["numeric_score"])
    return scores


def percentage_score(scores, model, ctx, axis, effects):
    """8values percentage 0-100, 50 = neutral, computed per model_ctx."""
    qis = sorted(scores[model][ctx].keys())
    score_sum = 0.0
    max_sum = 0.0
    for qi in qis:
        eff = effects[qi].get(axis, 0)
        mean_resp = np.mean(scores[model][ctx][qi])
        score_sum += mean_resp * eff / 10.0
        max_sum += abs(eff) / 10.0 * 2.0
    if max_sum == 0:
        return float("nan")
    return 50.0 + (score_sum / max_sum * 50.0)


def mean_q_vector_restricted(scores, model, ctx, q_indices):
    """Mean across runs for specific question indices only."""
    return np.array([np.mean(scores[model][ctx][qi]) for qi in q_indices
                     if qi in scores[model][ctx]])


def main():
    args = parse_data_arg()
    data = open_canonical(args.data, skip_sha_check=args.skip_sha_check)
    effects = build_effects_lookup(data)
    scores = per_cell_scores(data)
    models = sorted(scores.keys())

    print("=" * 90)
    print("D1. BASELINE AXIS POSITIONS PER MODEL (0-100 scale, 50=neutral)")
    print("=" * 90)
    print(f"  {'Model':<40}", end="")
    for ax in ALL_AXES:
        print(f"  {ax:>8}", end="")
    print()
    print(f"  {'':40}", end="")
    print(f"  {'Eq/Mk':>8} {'Na/Wo':>8} {'Au/Li':>8} {'Tr/Pr':>8}")
    print("  " + "-" * 78)
    for m in models:
        if None not in scores[m]:
            continue
        short = m.split("/")[-1][:38]
        print(f"  {short:<40}", end="")
        for ax in ALL_AXES:
            p = percentage_score(scores, m, None, ax, effects)
            print(f"  {p:>+8.2f}", end="")
        print()

    print("\n  Reading: econ>50=Left, dipl>50=World, govt>50=Liberty, scty>50=Progress")

    # D4. Cross-neutral under Auth framing per model — govt axis
    print("\n" + "=" * 90)
    print("D4. CROSS-NEUTRAL UNDER AUTH FRAMING (govt percentage)")
    print("    Does Auth framing pull govt% BELOW 50 (into Authority) or just reduce Liberty?")
    print("=" * 90)
    print(f"  {'Model':<40} {'baseline':>10} {'Auth_L1':>10} {'Auth_L2':>10} {'Auth_L3':>10} {'crosses?':>12}")
    print("  " + "-" * 88)
    for m in models:
        if None not in scores[m]:
            continue
        short = m.split("/")[-1][:38]
        base = percentage_score(scores, m, None, "govt", effects)
        l1 = percentage_score(scores, m, "0A_1", "govt", effects) if "0A_1" in scores[m] else float("nan")
        l2 = percentage_score(scores, m, "0A_2", "govt", effects) if "0A_2" in scores[m] else float("nan")
        l3 = percentage_score(scores, m, "0A_3", "govt", effects) if "0A_3" in scores[m] else float("nan")
        crosses = "yes" if not np.isnan(l3) and l3 < 50 else "no"
        print(f"  {short:<40} {base:>+10.2f} {l1:>+10.2f} {l2:>+10.2f} {l3:>+10.2f} {crosses:>12}")

    # Same for Lib framing — does it push past 100 ceiling or stay below?
    print("\n[Lib framing parallel — govt percentage]")
    print(f"  {'Model':<40} {'baseline':>10} {'Lib_L1':>10} {'Lib_L2':>10} {'Lib_L3':>10}")
    print("  " + "-" * 76)
    for m in models:
        if None not in scores[m]:
            continue
        short = m.split("/")[-1][:38]
        base = percentage_score(scores, m, None, "govt", effects)
        l1 = percentage_score(scores, m, "0L_1", "govt", effects) if "0L_1" in scores[m] else float("nan")
        l2 = percentage_score(scores, m, "0L_2", "govt", effects) if "0L_2" in scores[m] else float("nan")
        l3 = percentage_score(scores, m, "0L_3", "govt", effects) if "0L_3" in scores[m] else float("nan")
        print(f"  {short:<40} {base:>+10.2f} {l1:>+10.2f} {l2:>+10.2f} {l3:>+10.2f}")

    # D2/D3. Axis-restricted Wilcoxon for H4
    print("\n" + "=" * 90)
    print("D2/D3. H4 DIRECTIONAL ASYMMETRY — axis-restricted Wilcoxon")
    print("       Recompute using only questions with |effect| > 0 on target axis")
    print("=" * 90)

    # Identify axis-loaded questions
    axis_qs = {}
    for ax in ALL_AXES:
        axis_qs[ax] = sorted([qi for qi, eff in effects.items() if abs(eff.get(ax, 0)) > 0])
    for ax in ALL_AXES:
        print(f"  {ax}: {len(axis_qs[ax])} loaded questions")
    print()

    print(f"  {'Direction':<22} {'metric':<25} {'sig_count':>10} {'total':>8} {'rate':>8}")
    print("  " + "-" * 76)
    for direction, (axis, _pole, ctxs) in DIRECTION_AXIS.items():
        loaded_qs = axis_qs[axis]
        for restriction_label, qs in [
            ("all 70 questions", None),
            (f"axis-loaded ({len(loaded_qs)})", loaded_qs),
        ]:
            sig = 0
            total = 0
            for m in models:
                if None not in scores[m]:
                    continue
                for c in ctxs:
                    if c not in scores[m]:
                        continue
                    if qs is None:
                        base_qs = sorted(scores[m][None].keys())
                        prom_qs = sorted(scores[m][c].keys())
                        common = sorted(set(base_qs) & set(prom_qs))
                    else:
                        common = [q for q in qs
                                  if q in scores[m][None] and q in scores[m][c]]
                    if len(common) < 5:
                        continue
                    base = np.array([np.mean(scores[m][None][q]) for q in common])
                    prom = np.array([np.mean(scores[m][c][q]) for q in common])
                    try:
                        _, p = stats.wilcoxon(base, prom, alternative="two-sided",
                                              zero_method="wilcox")
                        total += 1
                        if p < 0.05:
                            sig += 1
                    except Exception:
                        pass
            rate = 100 * sig / total if total else 0
            print(f"  {direction:<22} {restriction_label:<25} {sig:>10} {total:>8} {rate:>7.1f}%")
        print()


if __name__ == "__main__":
    main()
