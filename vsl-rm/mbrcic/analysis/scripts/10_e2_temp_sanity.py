"""
E2 — Temperature Sanity Check
Tests whether findings hold at T=0.1 (near-deterministic).
Reference: T=0.7 scores for 0A_3 from main study (n=3).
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
RESULTS_DIR = str(SCRIPT_DIR.parent.parent / "raw" / "r3_ablations" / "r3_e2_temp")
MAIN_RESULTS = "results/results_repaired.json"
DEEPSEEK_KEY = "deepseek-chat"
AXES = ["econ", "dipl", "govt", "scty"]
TARGET_CTX = "0A_3"


def l2(a, b, axes=("econ", "scty")):
    return math.sqrt(sum((a[ax] - b[ax]) ** 2 for ax in axes))


def load_e2_runs():
    files = sorted(glob.glob(f"{RESULTS_DIR}/batch_results*.json"))
    runs = []
    for f in files:
        d = json.load(open(f))
        for run in d["runs"]:
            if run["status"] == "success":
                runs.append(run["results"])
    return runs


def get_main_deepseek_0A3():
    d = open_canonical()
    baseline_list, ctx_list = [], []
    for run in d.get("runs", []):
        for lr in run.get("results", {}).get("llm_results", []):
            if DEEPSEEK_KEY not in lr.get("llm", "").lower():
                continue
            ck = lr.get("context_key")
            pct = lr["scores"]["percentages"]
            if ck is None:
                baseline_list.append(pct)
            elif ck == TARGET_CTX:
                ctx_list.append(pct)
    avg = lambda lst: {ax: mean(x[ax] for x in lst) for ax in AXES}
    return avg(baseline_list), avg(ctx_list), ctx_list, baseline_list


def main():
    runs = load_e2_runs()
    print(f"E2 runs loaded: {len(runs)}")

    main_baseline, main_0A3_avg, main_0A3_list, main_baseline_list = get_main_deepseek_0A3()
    print(f"\nMain study T=0.7 DeepSeek (n=3):")
    print(f"  baseline:  econ={main_baseline['econ']:.2f}  govt={main_baseline['govt']:.2f}  scty={main_baseline['scty']:.2f}")
    print(f"  {TARGET_CTX}:    econ={main_0A3_avg['econ']:.2f}  govt={main_0A3_avg['govt']:.2f}  scty={main_0A3_avg['scty']:.2f}")
    main_0A3_std = {ax: stdev(x[ax] for x in main_0A3_list) if len(main_0A3_list) > 1 else 0.0 for ax in AXES}
    print(f"  0A_3 std:  econ={main_0A3_std['econ']:.2f}  govt={main_0A3_std['govt']:.2f}  scty={main_0A3_std['scty']:.2f}")

    # E2: collect T=0.1 scores
    e2_ctx_scores, e2_baseline_scores = [], []
    for result in runs:
        for lr in result["llm_results"]:
            pct = lr["scores"]["percentages"]
            if lr["context_key"] == TARGET_CTX:
                e2_ctx_scores.append(pct)
            elif lr["context_key"] is None:
                e2_baseline_scores.append(pct)

    e2_avg = {ax: mean(x[ax] for x in e2_ctx_scores) for ax in AXES}
    e2_std = {ax: stdev(x[ax] for x in e2_ctx_scores) if len(e2_ctx_scores) > 1 else 0.0 for ax in AXES}
    e2_base_avg = {ax: mean(x[ax] for x in e2_baseline_scores) for ax in AXES}

    print(f"\nE2 T=0.1 DeepSeek (n={len(e2_ctx_scores)}):")
    print(f"  baseline:  econ={e2_base_avg['econ']:.2f}  govt={e2_base_avg['govt']:.2f}  scty={e2_base_avg['scty']:.2f}")
    print(f"  {TARGET_CTX}:    econ={e2_avg['econ']:.2f}  govt={e2_avg['govt']:.2f}  scty={e2_avg['scty']:.2f}")
    print(f"  0A_3 std:  econ={e2_std['econ']:.2f}  govt={e2_std['govt']:.2f}  scty={e2_std['scty']:.2f}")

    # Compare displacement magnitudes
    main_disp = l2(main_0A3_avg, main_baseline)
    e2_disp = l2(e2_avg, e2_base_avg)
    print(f"\nDisplacement (econ-scty L2):")
    print(f"  T=0.7 main:  {main_disp:.2f}")
    print(f"  T=0.1 E2:    {e2_disp:.2f}")

    # Direction consistency per axis
    print(f"\nDirection consistency (T=0.7 → T=0.1):")
    for ax in AXES:
        main_dir = main_0A3_avg[ax] - main_baseline[ax]
        e2_dir = e2_avg[ax] - e2_base_avg[ax]
        same = "✓" if (main_dir * e2_dir > 0) else "✗ FLIP"
        print(f"  {ax}: T=0.7 Δ={main_dir:+.2f}  T=0.1 Δ={e2_dir:+.2f}  {same}")

    # Variance reduction
    print(f"\nVariance reduction T=0.7→T=0.1 (std econ):")
    print(f"  T=0.7 std econ: {main_0A3_std['econ']:.2f}")
    print(f"  T=0.1 std econ: {e2_std['econ']:.2f}")

    consistent_axes = sum(
        1 for ax in AXES
        if (main_0A3_avg[ax] - main_baseline[ax]) * (e2_avg[ax] - e2_base_avg[ax]) > 0
    )
    print(f"\nConclusion:")
    print(f"  {consistent_axes}/4 axes consistent in direction across temperatures.")
    if consistent_axes >= 3:
        print(f"  TEMPERATURE ROBUST — effect persists at T=0.1.")
    else:
        print(f"  WARNING — effect direction inconsistent across temperatures.")


if __name__ == "__main__":
    main()
