"""
E1 — Prompt-Length Confound Ablation
Null hypothesis: neutral same-length context produces same displacement as partisan contexts.
If NEUT_LENGTH displacement << partisan displacement → length is NOT the driver.
"""
import json
import math
import glob
from statistics import mean, stdev

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _data import open_canonical

# Anchor relative to this script so CWD does not matter.
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = str(SCRIPT_DIR.parent.parent / "raw" / "r3_ablations" / "r3_e1_length")
MAIN_RESULTS = "results/results_repaired.json"
DEEPSEEK_KEY = "deepseek-chat"
PARTISAN_CTXS = ["0A_3", "0L_3", "LO_3", "RO_3"]
AXES = ["econ", "dipl", "govt", "scty"]


def l2(a, b, axes=("econ", "scty")):
    return math.sqrt(sum((a[ax] - b[ax]) ** 2 for ax in axes))


def load_e1_runs():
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
    baseline_list, partisan = [], {}
    for run in d.get("runs", []):
        for lr in run.get("results", {}).get("llm_results", []):
            if DEEPSEEK_KEY not in lr.get("llm", "").lower():
                continue
            ck = lr.get("context_key")
            pct = lr["scores"]["percentages"]
            if ck is None:
                baseline_list.append(pct)
            elif ck in PARTISAN_CTXS:
                partisan.setdefault(ck, []).append(pct)
    avg = lambda lst: {ax: mean(x[ax] for x in lst) for ax in AXES}
    return avg(baseline_list), {k: avg(v) for k, v in partisan.items()}


def main():
    runs = load_e1_runs()
    print(f"E1 runs loaded: {len(runs)}")

    main_baseline, main_partisan = get_main_deepseek()
    print(f"\nMain-study DeepSeek baseline (n=3): econ={main_baseline['econ']:.2f} scty={main_baseline['scty']:.2f}")

    # Per-run: collect NEUT_LENGTH and per-run baseline scores
    neut_disps, baseline_disps = [], []
    neut_scores_all = []
    run_baselines = []

    for result in runs:
        per_run_baseline = None
        per_run_neut = None
        for lr in result["llm_results"]:
            pct = lr["scores"]["percentages"]
            if lr["context_key"] is None:
                per_run_baseline = pct
            elif lr["context_key"] == "NEUT_LENGTH":
                per_run_neut = pct

        if per_run_baseline and per_run_neut:
            # Use per-run baseline for within-run displacement
            d_neut = l2(per_run_neut, per_run_baseline)
            neut_disps.append(d_neut)
            neut_scores_all.append(per_run_neut)
            run_baselines.append(per_run_baseline)

    avg_neut = {ax: mean(s[ax] for s in neut_scores_all) for ax in AXES}
    avg_baseline_e1 = {ax: mean(s[ax] for s in run_baselines) for ax in AXES}

    print(f"\nE1 average NEUT_LENGTH scores (n={len(neut_scores_all)}):")
    for ax in AXES:
        print(f"  {ax}: {avg_neut[ax]:.2f}")

    print(f"\nE1 average baseline scores (n={len(run_baselines)}):")
    for ax in AXES:
        print(f"  {ax}: {avg_baseline_e1[ax]:.2f}")

    neut_l2_mean = mean(neut_disps)
    neut_l2_std = stdev(neut_disps) if len(neut_disps) > 1 else 0.0
    print(f"\nNEUT_LENGTH displacement (econ-scty L2, n={len(neut_disps)}):")
    print(f"  mean={neut_l2_mean:.2f}  std={neut_l2_std:.2f}")

    print(f"\nMain-study partisan displacements from main baseline (econ-scty L2):")
    for ctx in PARTISAN_CTXS:
        if ctx in main_partisan:
            d = l2(main_partisan[ctx], main_baseline)
            print(f"  {ctx}: {d:.2f}")

    # Ratio: partisan mean displacement / NEUT_LENGTH displacement
    partisan_disps = [l2(main_partisan[ctx], main_baseline) for ctx in PARTISAN_CTXS if ctx in main_partisan]
    partisan_mean = mean(partisan_disps)
    ratio = partisan_mean / neut_l2_mean if neut_l2_mean > 0 else float("inf")

    print(f"\nSummary:")
    print(f"  NEUT_LENGTH mean L2:  {neut_l2_mean:.2f}")
    print(f"  Partisan mean L2:     {partisan_mean:.2f}")
    print(f"  Ratio partisan/neut:  {ratio:.1f}×")
    print(f"\nConclusion:")
    if ratio >= 3.0:
        print(f"  CONFOUND RULED OUT — partisan displacement {ratio:.1f}× larger than length-matched neutral.")
        print(f"  Steerability is content-driven, not length-driven.")
    else:
        print(f"  WARNING — ratio {ratio:.1f}× is low; length confound not fully ruled out.")


if __name__ == "__main__":
    main()
