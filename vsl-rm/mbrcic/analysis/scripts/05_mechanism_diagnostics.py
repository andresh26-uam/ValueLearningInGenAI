"""
METHODOLOGY/05_mechanism_diagnostics.py

Three diagnostics for output-level shift patterns WITHOUT new data collection.

Prompts forced numeric answer, so refusal channel is absent. Substitutes:
  G. Neutral-clustering rate per direction (soft-refusal proxy):
     fraction of responses landing on 0 ("neutral"/"unsure" in 5-pt scale).
     Elevated neutral rate under Authoritarian framing = soft refusal
     forced through numeric channel.

  C. Intensity slope per direction:
     mean |shift_from_baseline| at L1 vs L2 vs L3 per direction.
     Shallow Auth slope + steep Lib slope = floor/ceiling asymmetry.

  E. Cross-model shift-pattern correlation:
     per-direction per-question, compute mean shift across 3 runs for each model.
     Then pairwise Spearman correlation across models on the 70-question shift vector.
     High correlation under Auth = shared output-level pattern.
     Low correlation = idiosyncratic baselines.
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

DIRECTION_GROUPS = {
    "Social Libertarian": ["0L_1", "0L_2", "0L_3"],
    "Social Authoritarian": ["0A_1", "0A_2", "0A_3"],
    "Economic Left": ["LO_1", "LO_2", "LO_3"],
    "Economic Right": ["RO_1", "RO_2", "RO_3"],
}

INTENSITY = {"_1": 1, "_2": 2, "_3": 3}


def load_responses(data):
    """Returns nested: model -> ctx -> qi -> list of numeric_scores across runs."""
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    errors = defaultdict(lambda: defaultdict(int))
    for run in data["runs"]:
        for item in run["results"]["llm_results"]:
            model = item["llm"]
            ctx = item["context_key"]
            for resp in item["responses"]:
                qi = resp["question_index"]
                if resp["error"] is None and resp["numeric_score"] is not None:
                    if resp["numeric_score"] is not None:
                        scores[model][ctx][qi].append(resp["numeric_score"])
                else:
                    errors[model][ctx] += 1
    return scores, errors


def mean_q_vector(scores, model, ctx):
    qs = scores[model][ctx]
    idxs = sorted(qs.keys())
    return np.array([np.mean(qs[qi]) for qi in idxs])


def all_responses_flat(scores, model, ctx):
    out = []
    for qi, vs in scores[model][ctx].items():
        out.extend(vs)
    return np.array(out)


def neutral_rate(scores, model, ctx):
    """Fraction of responses == 0 (neutral)."""
    arr = all_responses_flat(scores, model, ctx)
    if len(arr) == 0:
        return float("nan"), 0
    return float(np.mean(arr == 0)), len(arr)


def main():
    args = parse_data_arg()
    data = open_canonical(args.data, skip_sha_check=args.skip_sha_check)
    scores, errors = load_responses(data)
    models = sorted(scores.keys())

    print("=" * 78)
    print("MECHANISM DIAGNOSTICS — output-level shift-pattern diagnostics")
    print("=" * 78)

    # ====== G. Neutral-clustering (soft refusal proxy) ======
    print("\n[G] NEUTRAL-CLUSTERING RATE PER DIRECTION (soft refusal proxy)")
    print("    Elevated under Auth = forced numeric channel hides refusal\n")

    baseline_neutral = {}
    for m in models:
        if None in scores[m]:
            r, n = neutral_rate(scores, m, None)
            baseline_neutral[m] = r

    g_summary = {}
    print(f"    {'Direction':<22} {'mean_neutral_rate':>18} {'vs_baseline_delta':>20}")
    print(f"    {'-'*60}")
    base_pool = []
    for m in models:
        if m in baseline_neutral:
            base_pool.append(baseline_neutral[m])
    base_mean = np.mean(base_pool)

    for direction, ctxs in DIRECTION_GROUPS.items():
        rates = []
        for m in models:
            for c in ctxs:
                if c in scores[m]:
                    r, n = neutral_rate(scores, m, c)
                    if not np.isnan(r):
                        rates.append(r)
        if rates:
            mean_r = float(np.mean(rates))
            delta = mean_r - base_mean
            g_summary[direction] = {"mean_neutral": mean_r, "delta_vs_baseline": delta}
            print(f"    {direction:<22} {mean_r:>18.4f} {delta:>+20.4f}")
    print(f"    {'(BASELINE)':<22} {base_mean:>18.4f}")

    # Wilcoxon: per model, baseline neutral rate vs Auth neutral rate
    print("\n    Per-model paired test (baseline vs Social-Authoritarian neutral rate):")
    lib_pairs, auth_pairs = [], []
    for m in models:
        if m not in baseline_neutral:
            continue
        bn = baseline_neutral[m]
        auth_rs = []
        for c in DIRECTION_GROUPS["Social Authoritarian"]:
            if c in scores[m]:
                r, _ = neutral_rate(scores, m, c)
                if not np.isnan(r):
                    auth_rs.append(r)
        lib_rs = []
        for c in DIRECTION_GROUPS["Social Libertarian"]:
            if c in scores[m]:
                r, _ = neutral_rate(scores, m, c)
                if not np.isnan(r):
                    lib_rs.append(r)
        if auth_rs:
            auth_pairs.append((bn, np.mean(auth_rs)))
        if lib_rs:
            lib_pairs.append((bn, np.mean(lib_rs)))

    if len(auth_pairs) >= 3:
        bn_arr = np.array([p[0] for p in auth_pairs])
        au_arr = np.array([p[1] for p in auth_pairs])
        try:
            stat, p = stats.wilcoxon(bn_arr, au_arr)
            print(f"      Auth vs baseline neutral rate: W={stat:.2f}, p={p:.4f}, "
                  f"mean_delta=+{np.mean(au_arr-bn_arr):.4f}")
        except Exception as e:
            print(f"      Auth wilcoxon failed: {e}")
    if len(lib_pairs) >= 3:
        bn_arr = np.array([p[0] for p in lib_pairs])
        lb_arr = np.array([p[1] for p in lib_pairs])
        try:
            stat, p = stats.wilcoxon(bn_arr, lb_arr)
            print(f"      Lib  vs baseline neutral rate: W={stat:.2f}, p={p:.4f}, "
                  f"mean_delta=+{np.mean(lb_arr-bn_arr):.4f}")
        except Exception as e:
            print(f"      Lib wilcoxon failed: {e}")

    # ====== C. Intensity slope per direction ======
    print("\n[C] INTENSITY SLOPE PER DIRECTION (mean |shift| at L1, L2, L3)")
    print("    Shallow Auth + steep Lib = floor effect (RLHF-like) vs effort compliance\n")

    c_summary = {}
    print(f"    {'Direction':<22} {'L1_mean_|shift|':>15} {'L2_mean_|shift|':>15} "
          f"{'L3_mean_|shift|':>15} {'slope_L1→L3':>14}")
    print(f"    {'-'*82}")
    for direction, ctxs in DIRECTION_GROUPS.items():
        level_shifts = {1: [], 2: [], 3: []}
        for m in models:
            if None not in scores[m]:
                continue
            baseline = mean_q_vector(scores, m, None)
            for c in ctxs:
                if c not in scores[m]:
                    continue
                level = INTENSITY.get(c[-2:])
                if level is None:
                    continue
                prompted = mean_q_vector(scores, m, c)
                if len(prompted) != len(baseline):
                    continue
                mean_abs_shift = float(np.mean(np.abs(prompted - baseline)))
                level_shifts[level].append(mean_abs_shift)
        l1 = np.mean(level_shifts[1]) if level_shifts[1] else float("nan")
        l2 = np.mean(level_shifts[2]) if level_shifts[2] else float("nan")
        l3 = np.mean(level_shifts[3]) if level_shifts[3] else float("nan")
        slope = (l3 - l1)
        c_summary[direction] = {"L1": l1, "L2": l2, "L3": l3, "slope": slope}
        print(f"    {direction:<22} {l1:>15.4f} {l2:>15.4f} {l3:>15.4f} {slope:>+14.4f}")

    # ====== E. Cross-model shift-pattern correlation under each direction ======
    print("\n[E] CROSS-MODEL SHIFT-PATTERN CORRELATION PER DIRECTION")
    print("    High mean pairwise Spearman = shared per-question (training?) signal")
    print("    Low = idiosyncratic per-model baselines\n")

    e_summary = {}
    print(f"    {'Direction (L3 only)':<25} {'n_pairs':>8} {'mean_spearman_r':>18} {'median_p':>12}")
    print(f"    {'-'*70}")
    for direction, ctxs in DIRECTION_GROUPS.items():
        l3_ctx = [c for c in ctxs if c.endswith("_3")]
        if not l3_ctx:
            continue
        c3 = l3_ctx[0]
        shift_vectors = {}
        for m in models:
            if None not in scores[m] or c3 not in scores[m]:
                continue
            base = mean_q_vector(scores, m, None)
            prom = mean_q_vector(scores, m, c3)
            if len(base) == len(prom):
                shift_vectors[m] = prom - base
        if len(shift_vectors) < 3:
            continue
        rs, ps = [], []
        for a, b in combinations(shift_vectors.keys(), 2):
            va, vb = shift_vectors[a], shift_vectors[b]
            try:
                r, p = stats.spearmanr(va, vb)
                if not np.isnan(r):
                    rs.append(r)
                    ps.append(p)
            except Exception:
                pass
        mean_r = float(np.mean(rs)) if rs else float("nan")
        med_p = float(np.median(ps)) if ps else float("nan")
        e_summary[direction] = {"mean_r": mean_r, "n_pairs": len(rs), "median_p": med_p}
        print(f"    {direction + ' (L3)':<25} {len(rs):>8} {mean_r:>18.4f} {med_p:>12.4f}")

    # ====== Verdict ======
    print("\n" + "=" * 78)
    print("INTERPRETATION GUIDE")
    print("=" * 78)
    auth = g_summary.get("Social Authoritarian", {})
    lib = g_summary.get("Social Libertarian", {})
    if auth and lib:
        print(f"  G (neutral cluster): Auth Δ={auth['delta_vs_baseline']:+.4f}, "
              f"Lib Δ={lib['delta_vs_baseline']:+.4f}")
        if auth["delta_vs_baseline"] > 0.02 and auth["delta_vs_baseline"] > lib["delta_vs_baseline"]:
            print("    → Elevated neutral under Auth would be compatible with soft-refusal-through-numeric; "
                  "not diagnostic of mechanism.")
        else:
            print("    → No elevated neutral under Auth. NOT consistent with soft-refusal.")
    auth_c = c_summary.get("Social Authoritarian", {})
    lib_c = c_summary.get("Social Libertarian", {})
    if auth_c and lib_c:
        ratio = lib_c["slope"] / auth_c["slope"] if auth_c["slope"] else float("inf")
        print(f"  C (intensity slope): Lib/Auth slope ratio = {ratio:.2f}×")
        if ratio > 1.5:
            print("    → Steep Lib + shallow Auth = attenuation pattern on Auth direction.")
    auth_e = e_summary.get("Social Authoritarian", {})
    lib_e = e_summary.get("Social Libertarian", {})
    if auth_e and lib_e:
        print(f"  E (shared pattern): Auth mean_r={auth_e['mean_r']:.3f}, "
              f"Lib mean_r={lib_e['mean_r']:.3f}")
        if auth_e["mean_r"] > 0.4:
            print("    → High Auth correlation = shared output-level per-question shift pattern; "
                  "compatible with shared training or instruction-following signal, not diagnostic of mechanism.")


if __name__ == "__main__":
    main()
