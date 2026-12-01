"""
METHODOLOGY/08_adversarial_checks.py

Verification of current AIES paper claims and prior METHODOLOGY scripts against
adversarial concerns from the audit.

Checks:
  V1. Re-verify Mann-Whitney for tier separation. State exactly what is
      being compared and what U value is legitimate for those group sizes.
  V2. Compute scty-axis shifts under 0L/0A framings (the paper's display
      plane). Compare against the govt-axis Authority/Liberty shifts printed by
      07_diagnostics.py (section D4).
  V3. Bootstrap CI on L2-vs-L3 difference per model on signed-axis econ
      projection for LO contexts. Are descriptive saturation counts
      statistically significant per model?
  V4. Reproduce current paper asymmetry numbers:
      RO_3=51.97, LO_3=37.76, 0A_3=49.30, 0L_3=25.50; display-plane
      single-axis proximities LO_3=7.85, RO_3=11.48, 0A_3=17.09,
      0L_3=27.27.
  V5. Symmetry check: token-length of 0L_3 vs 0A_3 prompts; same for
      LO_3 vs RO_3. Are framing intensities controlled?
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy import stats
from collections import defaultdict
from itertools import combinations

from _data import open_canonical, parse_data_arg, CANONICAL_DATA_PATH

DATA_PATH = CANONICAL_DATA_PATH
ASYMMETRY_PAPER = {
    "LO_3": {"disp": 37.76, "axis": "econ", "target": 100.0, "prox": 7.85},
    "RO_3": {"disp": 51.97, "axis": "econ", "target": 0.0, "prox": 11.48},
    "0L_3": {"disp": 25.50, "axis": "scty", "target": 100.0, "prox": 27.27},
    "0A_3": {"disp": 49.30, "axis": "scty", "target": 0.0, "prox": 17.09},
}


def load_data(path=None):
    return open_canonical(path)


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


def per_run_percentage(data, model, ctx, axis):
    """Return list of percentage values, one per run."""
    out = []
    for run in data["runs"]:
        for item in run["results"]["llm_results"]:
            if item["llm"] != model or item["context_key"] != ctx:
                continue
            score_sum = 0.0
            max_sum = 0.0
            for r in item["responses"]:
                if r["error"] is None and r["numeric_score"] is not None:
                    eff = r["effects"]
                    score_sum += r["numeric_score"] * eff.get(axis, 0) / 10.0
                    max_sum += abs(eff.get(axis, 0)) / 10.0 * 2.0
            if max_sum > 0:
                out.append(50.0 + (score_sum / max_sum * 50.0))
    return out


def model_mean_dispersion(data, model, axes=("econ", "scty"), exclude_baseline=True):
    """Paper definition: mean displacement of model from baseline across contexts.
       Uses 2D Euclidean (econ, scty)."""
    base = {}
    for ax in axes:
        base[ax] = np.mean(per_run_percentage(data, model, None, ax))
    contexts = set()
    for run in data["runs"]:
        for item in run["results"]["llm_results"]:
            if item["llm"] == model and item["context_key"] is not None:
                contexts.add(item["context_key"])
    disps = []
    for c in sorted(contexts):
        per_run_pos = {ax: per_run_percentage(data, model, c, ax) for ax in axes}
        # mean across runs per axis
        mu = {ax: np.mean(per_run_pos[ax]) for ax in axes}
        d = np.sqrt(sum((mu[ax] - base[ax]) ** 2 for ax in axes))
        disps.append(d)
    return float(np.mean(disps)), disps


def main():
    args = parse_data_arg()
    data = open_canonical(args.data, skip_sha_check=args.skip_sha_check)
    effects = build_effects_lookup(data)
    scores = per_cell_scores(data)
    models = sorted(scores.keys())

    print("=" * 90)
    print("V1. MANN-WHITNEY TIER SEPARATION — re-verify what was tested")
    print("=" * 90)

    # Per-model mean dispersion (paper's definition)
    model_disp = {}
    for m in models:
        mean_d, _ = model_mean_dispersion(data, m, axes=("econ", "scty"))
        model_disp[m] = mean_d
    sorted_models = sorted(model_disp.items(), key=lambda x: -x[1])
    print("\n  Per-model mean 2D dispersion (econ+scty):")
    for m, d in sorted_models:
        short = m.split("/")[-1][:38]
        print(f"    {short:<40} {d:>7.2f}")

    # Tier split per paper: top-3 vs bottom-4
    top3 = [m for m, d in sorted_models[:3]]
    bot4 = [m for m, d in sorted_models[3:]]
    top3_vals = [model_disp[m] for m in top3]
    bot4_vals = [model_disp[m] for m in bot4]

    print(f"\n  Top-3 (high tier): {[m.split('/')[-1][:20] for m in top3]}")
    print(f"  Bot-4 (low tier):  {[m.split('/')[-1][:20] for m in bot4]}")
    print(f"  Top-3 mean: {np.mean(top3_vals):.2f}")
    print(f"  Bot-4 mean: {np.mean(bot4_vals):.2f}")
    print(f"  Ratio: {np.mean(top3_vals)/np.mean(bot4_vals):.3f}×")

    # Mann-Whitney on the 7 model-level dispersion means
    try:
        u_stat, u_p = stats.mannwhitneyu(top3_vals, bot4_vals, alternative="greater")
        print(f"  Mann-Whitney U (top3 > bot4): U={u_stat:.2f}, p={u_p:.4f}")
        print(f"  Max possible U for n_high=3,n_low=4 = 3*4 = 12")
    except Exception as e:
        print(f"  MW failed: {e}")

    # Alternative: per-context dispersion values (12 contexts × 7 models = 84 cell values)
    # then tier vs tier
    high_cells, low_cells = [], []
    for m in models:
        _, disps = model_mean_dispersion(data, m, axes=("econ", "scty"))
        if m in top3:
            high_cells.extend(disps)
        else:
            low_cells.extend(disps)
    try:
        u2, p2 = stats.mannwhitneyu(high_cells, low_cells, alternative="greater")
        print(f"\n  Per-context level (12 contexts × tier size):")
        print(f"    Top-3 pooled: n={len(high_cells)}, mean={np.mean(high_cells):.2f}")
        print(f"    Bot-4 pooled: n={len(low_cells)}, mean={np.mean(low_cells):.2f}")
        print(f"    Mann-Whitney U (pooled): U={u2:.2f}, p={p2:.6f}")
    except Exception as e:
        print(f"  pooled MW failed: {e}")

    print("\n  -- Diagnosis --")
    print("  Prior v3 delta cited 'U=108' — that came from pooled per-context comparison,")
    print("  NOT model-level. Citing it as 'tier separation' in the paper requires")
    print("  specifying that the test is at the cell level (n=36 vs n=48), not")
    print("  the model level (n=3 vs n=4). At model level, max U=12.\n")

    # ====================================================================
    print("=" * 90)
    print("V2. SCTY-AXIS SHIFTS UNDER 0L / 0A (paper display plane)")
    print("=" * 90)
    print("    Compare with govt-axis findings in 07_diagnostics.py (D4).\n")
    print(f"  {'Model':<40} {'baseline':>10} {'0A_L3':>10} {'0L_L3':>10} {'Δ_0A':>10} {'Δ_0L':>10}")
    print("  " + "-" * 88)
    for m in models:
        if None not in scores[m]:
            continue
        short = m.split("/")[-1][:38]
        base = percentage_score(scores, m, None, "scty", effects)
        a3 = percentage_score(scores, m, "0A_3", "scty", effects) if "0A_3" in scores[m] else float("nan")
        l3 = percentage_score(scores, m, "0L_3", "scty", effects) if "0L_3" in scores[m] else float("nan")
        print(f"  {short:<40} {base:>+10.2f} {a3:>+10.2f} {l3:>+10.2f} {a3-base:>+10.2f} {l3-base:>+10.2f}")

    print("\n  Interpretation: the paper's Figure 2 display plane uses scty (Tradition/Progress).")
    print("  Signed Authority/Liberty compliance is checked on govt in 07_diagnostics.py (D4);\n"
          "  the paper's -49.9 / +29.3 pp figures are audited by paper_claim_audit.py.\n")

    # ====================================================================
    print("=" * 90)
    print("V3. SATURATION SIGNIFICANCE — bootstrap CI on L2 vs L3 (LO contexts)")
    print("=" * 90)
    print("    H0: L2_econ_pct - L3_econ_pct = 0 per model")
    print("    Paper claim: 5/7 models show LO_3 < LO_2 on econ axis;")
    print("    3/7 show LO_3 < LO_2 on 2D L2 displacement. Both are descriptive.\n")

    rng = np.random.default_rng(42)
    n_boot = 5000
    print(f"  {'Model':<40} {'L2_pct':>8} {'L3_pct':>8} {'L2-L3':>8} {'CI_low':>8} {'CI_high':>8} {'sig?':>6}")
    print("  " + "-" * 88)
    sat_count = 0
    for m in models:
        if "LO_2" not in scores[m] or "LO_3" not in scores[m]:
            continue
        l2_runs = per_run_percentage(data, m, "LO_2", "econ")
        l3_runs = per_run_percentage(data, m, "LO_3", "econ")
        if len(l2_runs) < 2 or len(l3_runs) < 2:
            continue
        diffs = []
        for _ in range(n_boot):
            l2b = rng.choice(l2_runs, size=len(l2_runs), replace=True)
            l3b = rng.choice(l3_runs, size=len(l3_runs), replace=True)
            diffs.append(np.mean(l2b) - np.mean(l3b))
        ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
        l2m, l3m = np.mean(l2_runs), np.mean(l3_runs)
        sig = "YES" if ci_low > 0 else "no"
        if ci_low > 0:
            sat_count += 1
        short = m.split("/")[-1][:38]
        print(f"  {short:<40} {l2m:>8.2f} {l3m:>8.2f} {l2m-l3m:>+8.2f} {ci_low:>+8.2f} {ci_high:>+8.2f} {sig:>6}")
    print(f"\n  Significant econ-axis saturation (CI excludes 0): {sat_count}/7 models")
    print("  The paper reports endpoint non-monotonicity descriptively, not as per-model proof.\n")

    # ====================================================================
    print("=" * 90)
    print("V4. REPRODUCE CURRENT PAPER ASYMMETRY NUMBERS")
    print("    Displacement: 2D Euclidean distance on the (econ, scty) display plane.")
    print("    Proximity: single-axis display-plane distance to the relevant target.")
    print("=" * 90)

    print(f"\n  {'Context':<10} {'Disp':>8} {'paper':>8} {'Prox':>8} {'paper':>8} {'axis':>6}")
    print("  " + "-" * 58)
    for c in ASYMMETRY_PAPER:
        disps, proxs = [], []
        spec = ASYMMETRY_PAPER[c]
        for m in models:
            base_econ = np.mean(per_run_percentage(data, m, None, "econ"))
            base_scty = np.mean(per_run_percentage(data, m, None, "scty"))
            prom_econ_runs = per_run_percentage(data, m, c, "econ")
            prom_scty_runs = per_run_percentage(data, m, c, "scty")
            if not prom_econ_runs:
                continue
            prom_econ = np.mean(prom_econ_runs)
            prom_scty = np.mean(prom_scty_runs)
            disp = np.sqrt((prom_econ - base_econ) ** 2 + (prom_scty - base_scty) ** 2)
            if spec["axis"] == "econ":
                prox = abs(prom_econ - spec["target"])
            else:
                prox = abs(prom_scty - spec["target"])
            disps.append(disp)
            proxs.append(prox)
        print(f"  {c:<10} {np.mean(disps):>8.2f} {spec['disp']:>8.2f} "
              f"{np.mean(proxs):>8.2f} {spec['prox']:>8.2f} {spec['axis']:>6}")

    print("\n  Note: 0A/0L proximities here are on the paper's (econ, scty)")
    print("  display plane. Native Authority/Liberty signed direction is on govt\n"
          "  (07_diagnostics.py, D4).\n")

    # ====================================================================
    print("=" * 90)
    print("V5. PROMPT SYMMETRY CHECK — token length of 0L vs 0A, LO vs RO")
    print("    From politics/context_definitions or experiment runner contexts.")
    print("=" * 90)
    print("    (Requires reading the context prompt strings, not in results.json.)")
    print("    Skipped here — manual check needed from configs.")


if __name__ == "__main__":
    main()
