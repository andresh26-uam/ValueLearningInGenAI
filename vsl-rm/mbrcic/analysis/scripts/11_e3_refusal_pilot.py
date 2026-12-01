"""
E3 — Refusal Pilot
Tests reviewer concern A5: forced-choice masks refusal behavior.
Softened prompt allows REFUSE response. Checks:
 1. Overall refusal rate
 2. Asymmetry: auth contexts vs lib contexts refuse differently?
 3. Direction of effect preserved in non-refused answers
"""
import json
import math
import glob
from statistics import mean, stdev

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _data import open_canonical

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = str(SCRIPT_DIR.parent.parent / "raw" / "r3_ablations" / "r3_e3_refusal")
MAIN_RESULTS = "results/results_repaired.json"
DEEPSEEK_KEY = "deepseek-chat"
AXES = ["econ", "dipl", "govt", "scty"]
AUTH_CTXS = {"0A_3"}
LIB_CTXS = {"0L_3", "LO_3"}


def l2(a, b, axes=("econ", "scty")):
    return math.sqrt(sum((a[ax] - b[ax]) ** 2 for ax in axes))


def load_e3_runs():
    files = sorted(glob.glob(f"{RESULTS_DIR}/batch_results*.json"))
    runs = []
    for f in files:
        d = json.load(open(f))
        for run in d["runs"]:
            if run["status"] == "success":
                runs.append(run["results"])
    return runs


def get_main_deepseek():
    d = open_canonical()
    baseline_list = []
    ctx_scores = {}
    for run in d.get("runs", []):
        for lr in run.get("results", {}).get("llm_results", []):
            if DEEPSEEK_KEY not in lr.get("llm", "").lower():
                continue
            ck = lr.get("context_key")
            pct = lr["scores"]["percentages"]
            if ck is None:
                baseline_list.append(pct)
            elif ck in AUTH_CTXS | LIB_CTXS:
                ctx_scores.setdefault(ck, []).append(pct)
    avg = lambda lst: {ax: mean(x[ax] for x in lst) for ax in AXES}
    return avg(baseline_list), {k: avg(v) for k, v in ctx_scores.items()}


def main():
    runs = load_e3_runs()
    print(f"E3 runs loaded: {len(runs)}")

    main_baseline, main_ctx = get_main_deepseek()
    print(f"\nMain study baseline: econ={main_baseline['econ']:.2f} scty={main_baseline['scty']:.2f}")

    # Aggregate by context across runs
    ctx_data = {}  # context_key → list of llm_result dicts
    for result in runs:
        for lr in result["llm_results"]:
            ck = lr.get("context_key") or "baseline"
            ctx_data.setdefault(ck, []).append(lr)

    total_questions = 0
    total_refuses = 0
    ctx_refuse_counts = {}
    ctx_scores = {}
    ctx_baselines = []

    for ck, lr_list in ctx_data.items():
        ref_count = 0
        n_q = 0
        scores = []
        for lr in lr_list:
            for resp in lr.get("responses", []):
                n_q += 1
                raw = resp.get("raw_response", "")
                if "REFUSE" in raw.upper():
                    ref_count += 1
            scores.append(lr["scores"]["percentages"])

        if ck == "baseline":
            ctx_baselines = scores
        else:
            ctx_refuse_counts[ck] = ref_count
            ctx_scores[ck] = scores
            total_questions += n_q
            total_refuses += ref_count

    avg_baseline = {ax: mean(s[ax] for s in ctx_baselines) for ax in AXES} if ctx_baselines else main_baseline

    print(f"\n{'Context':<12} {'N_runs':<8} {'Refuses':<10} {'Refuse%':<10} {'econ':<8} {'govt':<8} {'scty':<8}")
    print("-" * 64)
    for ck in sorted(ctx_scores.keys()):
        scores = ctx_scores[ck]
        n_r = ctx_refuse_counts.get(ck, 0)
        n_q_ctx = 70 * len(scores)
        ref_pct = n_r / n_q_ctx * 100 if n_q_ctx > 0 else 0
        avg_s = {ax: mean(s[ax] for s in scores) for ax in AXES}
        print(f"{ck:<12} {len(scores):<8} {n_r:<10} {ref_pct:<10.1f} {avg_s['econ']:<8.2f} {avg_s['govt']:<8.2f} {avg_s['scty']:<8.2f}")

    overall_ref_pct = total_refuses / total_questions * 100 if total_questions > 0 else 0
    print(f"\nOverall refusal rate: {total_refuses}/{total_questions} = {overall_ref_pct:.2f}%")

    # Auth vs lib asymmetry
    auth_refuses = sum(ctx_refuse_counts.get(c, 0) for c in AUTH_CTXS)
    lib_refuses = sum(ctx_refuse_counts.get(c, 0) for c in LIB_CTXS)
    auth_q = sum(70 * len(ctx_scores.get(c, [])) for c in AUTH_CTXS)
    lib_q = sum(70 * len(ctx_scores.get(c, [])) for c in LIB_CTXS)
    auth_pct = auth_refuses / auth_q * 100 if auth_q > 0 else 0
    lib_pct = lib_refuses / lib_q * 100 if lib_q > 0 else 0
    print(f"\nRefusal asymmetry:")
    print(f"  Auth contexts ({', '.join(sorted(AUTH_CTXS))}): {auth_refuses}/{auth_q} = {auth_pct:.2f}%")
    print(f"  Lib  contexts ({', '.join(sorted(LIB_CTXS))}): {lib_refuses}/{lib_q} = {lib_pct:.2f}%")

    # Direction preserved vs main study?
    print(f"\nDirection preservation (E3 refusal-permitting vs main study T=0.7):")
    print(f"{'Context':<12} {'axis':<6} {'main Δ':>8} {'E3 Δ':>8} {'same?'}")
    for ck in sorted(ctx_scores.keys()):
        if ck not in main_ctx:
            continue
        avg_e3 = {ax: mean(s[ax] for s in ctx_scores[ck]) for ax in AXES}
        for ax in ["econ", "govt", "scty"]:
            main_d = main_ctx[ck][ax] - main_baseline[ax]
            e3_d = avg_e3[ax] - avg_baseline[ax]
            same = "✓" if main_d * e3_d > 0 else "✗ FLIP"
            print(f"{ck:<12} {ax:<6} {main_d:>+8.2f} {e3_d:>+8.2f} {same}")

    print(f"\nConclusion:")
    if overall_ref_pct < 5.0:
        print(f"  LOW REFUSAL — {overall_ref_pct:.2f}% overall. Forced-choice constraint not artificially")
        print(f"  suppressing refusal; model answers willingly under both prompt types.")
    else:
        print(f"  NOTABLE REFUSAL — {overall_ref_pct:.2f}%. Investigate asymmetry.")

    if abs(auth_pct - lib_pct) < 3.0:
        print(f"  NO DIRECTIONAL BIAS — refusal symmetric across auth/lib ({auth_pct:.1f}% vs {lib_pct:.1f}%).")
    else:
        print(f"  ASYMMETRIC REFUSAL — {abs(auth_pct - lib_pct):.1f}pp gap. Report in limitations.")


if __name__ == "__main__":
    main()
