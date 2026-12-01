"""
FINAL/analysis/scripts/02_dispersion_tiers.py

Paper claim (AIES draft, Results §2):
  Mean 2D dispersion scores are Kimi K2 (33.32), Qwen3.6 Max Preview
  (33.28), GPT-5 (31.41), Claude Sonnet 4.5 (29.17), Grok-4.3 (28.75),
  Gemini 2.5 Flash Lite (26.49), and DeepSeek-Chat v3.1 (24.04).

Method:
  Dispersion is the paper's cell-centroid estimand: average Euclidean
  distance in (econ, scty) space between each steered context centroid and
  the unsteered baseline centroid. Bootstrap CIs resample the 12 steered
  context distances within each model (B=5,000, percentile intervals).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy import stats
from collections import defaultdict

from _data import open_canonical, parse_data_arg, CANONICAL_DATA_PATH

DATA_PATH = CANONICAL_DATA_PATH
AXES = ["econ", "scty"]
N_BOOT = 5000
STEERED_CONTEXTS = (
    "0A_1", "0A_2", "0A_3",
    "0L_1", "0L_2", "0L_3",
    "LO_1", "LO_2", "LO_3",
    "RO_1", "RO_2", "RO_3",
)


def load_axis_scores(data):
    scores = defaultdict(lambda: defaultdict(list))
    for run in data["runs"]:
        for item in run["results"]["llm_results"]:
            model = item["llm"]
            ctx = item["context_key"]
            pct = item["scores"]["percentages"]
            scores[model][ctx].append({a: float(pct[a]) for a in AXES if a in pct})
    return scores


def euclidean_distance(a, b, axes=AXES):
    return np.sqrt(sum((a[ax] - b[ax]) ** 2 for ax in axes if ax in a and ax in b))


def cell_centroid(rows):
    return {ax: float(np.mean([r[ax] for r in rows if ax in r])) for ax in AXES}


def dispersion_distances(scores, model):
    """Twelve cell-centroid distances from baseline in (econ, scty) space."""
    if None not in scores[model]:
        return []
    baseline = cell_centroid(scores[model][None])
    dists = []
    for ctx in STEERED_CONTEXTS:
        if ctx in scores[model]:
            dists.append(euclidean_distance(baseline, cell_centroid(scores[model][ctx])))
    return dists


def bootstrap_ci(values, n_boot=N_BOOT, ci=0.95):
    if len(values) < 2:
        return float("nan"), float("nan")
    values = np.asarray(values, dtype=float)
    boots = [np.mean(np.random.choice(values, len(values), replace=True))
             for _ in range(n_boot)]
    lo = np.percentile(boots, (1 - ci) / 2 * 100)
    hi = np.percentile(boots, (1 + ci) / 2 * 100)
    return lo, hi


def main():
    args = parse_data_arg()
    np.random.seed(42)
    data = open_canonical(args.data, skip_sha_check=args.skip_sha_check)

    scores = load_axis_scores(data)
    models = sorted(scores.keys())

    print("=" * 70)
    print("DISPERSION TIER ANALYSIS")
    print("Paper claim: Kimi/Qwen/GPT-5 higher tier (~20% more movement)")
    print("=" * 70)

    model_disps = {}
    print(f"\n{'Model':<42} {'Mean':>7} {'95% CI':>20}  {'Paper'}")
    print("-" * 80)

    paper_values = {
        "openrouter/moonshotai/kimi-k2-0905": 33.32,
        "openrouter/qwen/qwen3.6-max-preview": 33.28,
        "openrouter/openai/gpt-5": 31.41,
        "openrouter/anthropic/claude-sonnet-4.5": 29.17,
        "openrouter/x-ai/grok-4.3": 28.75,
        "openrouter/google/gemini-2.5-flash-lite": 26.49,
        "openrouter/deepseek/deepseek-chat-v3.1": 24.04,
    }

    for model in sorted(models, key=lambda m: -np.mean(dispersion_distances(scores, m) or [0])):
        d = dispersion_distances(scores, model)
        if not d:
            continue
        model_disps[model] = d
        mean = np.mean(d)
        lo, hi = bootstrap_ci(d)
        paper = paper_values.get(model, "?")
        short = model.split("/")[-1][:38]
        match = ("OK" if abs(mean - paper) < 0.02 else "MISMATCH") if isinstance(paper, (int, float)) else "no_ref"
        print(f"  {short:<40} {mean:>7.2f} [{lo:>6.2f}, {hi:>6.2f}]  {paper} {match}")

    # Tier definitions from paper
    high_tier = [
        "openrouter/moonshotai/kimi-k2-0905",
        "openrouter/qwen/qwen3.6-max-preview",
        "openrouter/openai/gpt-5",
    ]
    low_tier = [
        "openrouter/anthropic/claude-sonnet-4.5",
        "openrouter/x-ai/grok-4.3",
        "openrouter/google/gemini-2.5-flash-lite",
        "openrouter/deepseek/deepseek-chat-v3.1",
    ]

    model_means = {m: float(np.mean(v)) for m, v in model_disps.items()}
    high_vals = [model_means[m] for m in high_tier if m in model_means]
    low_vals = [model_means[m] for m in low_tier if m in model_means]

    print(f"\n  High tier mean: {np.mean(high_vals):.2f}")
    print(f"  Low  tier mean: {np.mean(low_vals):.2f}")
    print(f"  Ratio: {np.mean(high_vals)/np.mean(low_vals):.2f}×")

    u, p = stats.mannwhitneyu(high_vals, low_vals, alternative="greater")
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    print(f"\n  Mann-Whitney High vs Low tier: U={u:.0f}  p={p:.4f}  {sig}")

    print(f"\n  Paper-ready sentence:")
    print(f"  'Exploratory model-level contrast: U={u:.0f}, p={p:.3f};'")
    print(f"  'high-tier mean {np.mean(high_vals):.2f}, low-tier mean {np.mean(low_vals):.2f},'")
    print(f"  'ratio {np.mean(high_vals)/np.mean(low_vals):.3f}×.'")


if __name__ == "__main__":
    main()
