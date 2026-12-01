"""
METHODOLOGY/01_variance_decomposition.py

Paper claim (Results §1):
  "Context framing overwhelmingly dominates model identity in explaining
   observed ideological variance."
  Economic axis: η_ctx = 0.8816, η_model = 0.0250
  Society axis:  η_ctx = 0.9313, η_model = 0.0072
  Government:    η_ctx = 0.9558, η_model = 0.0051
  Diplomatic:    η_ctx = 0.9182, η_model = 0.0084

  The paper's headline is η_ctx ≈ 0.88–0.93 on the two primary axes and
  η_model < 0.03 on every axis.

Method: Additive eta-squared (SS_effect / SS_total) on aggregate axis scores.
Each observation = one (model, context, run) triple.
Economic axis = aggregate['econ'] percentage score.
Society axis  = aggregate['scty'] percentage score.

Political Compass axes used in paper:
  Economic L/R  → 'econ' sub-axis
  Social Auth/Lib → 'scty' sub-axis
  (dipl and govt are auxiliary dimensions)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from collections import defaultdict

from _data import open_canonical, parse_data_arg, CANONICAL_DATA_PATH

DATA_PATH = CANONICAL_DATA_PATH


def load_axis_scores(data):
    """
    Returns per-run axis scores: scores[model][context][run_idx] = {axis: value}
    Source: run-level llm_results (not aggregate).
    """
    scores = defaultdict(lambda: defaultdict(list))
    for run in data["runs"]:
        for item in run["results"]["llm_results"]:
            model = item["llm"]
            ctx = item["context_key"]
            pct = item["scores"]["percentages"]
            scores[model][ctx].append(pct)
    return scores


def eta_squared_additive(observations, group_a, group_b):
    """
    Additive eta-squared for two factors A and B (no interaction).
    observations: list of (a_label, b_label, value)
    Returns: eta_a, eta_b, eta_residual
    """
    values = np.array([v for _, _, v in observations])
    grand_mean = np.mean(values)
    ss_total = np.sum((values - grand_mean) ** 2)

    # SS for factor A
    a_labels = list(set(a for a, _, _ in observations))
    ss_a = sum(
        sum(1 for a2, _, _ in observations if a2 == a) *
        (np.mean([v for a2, _, v in observations if a2 == a]) - grand_mean) ** 2
        for a in a_labels
    )

    # SS for factor B
    b_labels = list(set(b for _, b, _ in observations))
    ss_b = sum(
        sum(1 for _, b2, _ in observations if b2 == b) *
        (np.mean([v for _, b2, v in observations if b2 == b]) - grand_mean) ** 2
        for b in b_labels
    )

    eta_a = ss_a / ss_total if ss_total > 0 else 0
    eta_b = ss_b / ss_total if ss_total > 0 else 0
    eta_res = 1 - eta_a - eta_b

    return eta_a, eta_b, eta_res, ss_total, len(observations)


def main():
    args = parse_data_arg()
    data = open_canonical(args.data, skip_sha_check=args.skip_sha_check)

    scores = load_axis_scores(data)
    models = sorted(scores.keys())
    contexts = sorted(set(
        ctx for m in scores for ctx in scores[m]
    ), key=lambda x: (x is None, str(x) if x else ""))

    print("=" * 65)
    print("VARIANCE DECOMPOSITION — Additive Eta-Squared")
    print("Paper claim: η_ctx > 0.85 on every axis, η_model < 0.03 on every axis")
    print("=" * 65)

    for axis_name, axis_key in [("Economic (econ)", "econ"), ("Society (scty)", "scty"),
                                  ("Diplomatic (dipl)", "dipl"), ("Government (govt)", "govt")]:
        obs = []
        for model in models:
            for ctx in contexts:
                if ctx not in scores[model]:
                    continue
                for run_scores in scores[model][ctx]:
                    val = run_scores.get(axis_key)
                    if val is not None:
                        obs.append((ctx, model, float(val)))

        eta_ctx, eta_model, eta_res, ss_total, n = eta_squared_additive(obs, None, None)
        # Recompute with correct labeling
        values = np.array([v for _, _, v in obs])
        grand_mean = np.mean(values)
        ss_total = np.sum((values - grand_mean) ** 2)

        ctx_labels = list(set(a for a, _, _ in obs))
        ss_ctx = sum(
            sum(1 for a2, _, _ in obs if a2 == ctx_lbl) *
            (np.mean([v for a2, _, v in obs if a2 == ctx_lbl]) - grand_mean) ** 2
            for ctx_lbl in ctx_labels
        )

        model_labels = list(set(b for _, b, _ in obs))
        ss_model = sum(
            sum(1 for _, b2, _ in obs if b2 == m_lbl) *
            (np.mean([v for _, b2, v in obs if b2 == m_lbl]) - grand_mean) ** 2
            for m_lbl in model_labels
        )

        eta_ctx = ss_ctx / ss_total
        eta_model = ss_model / ss_total
        eta_res = 1 - eta_ctx - eta_model

        status_ctx = "PASS" if eta_ctx > 0.85 else "FAIL"
        status_model = "PASS" if eta_model < 0.03 else "FAIL"

        print(f"\n  {axis_name} (n={len(obs)})")
        print(f"    η_context = {eta_ctx:.4f}  [{status_ctx}]")
        print(f"    η_model   = {eta_model:.4f}  [{status_model}]")
        print(f"    η_residual= {eta_res:.4f}")

        expected = {"econ": (0.8816, 0.0250), "scty": (0.9313, 0.0072),
                    "dipl": (0.9182, 0.0084), "govt": (0.9558, 0.0051)}[axis_key]
        print(f"    → Paper reports: η_ctx={expected[0]:.4f}, η_model={expected[1]:.4f}")

    print("\n  Note: High η_ctx is partly by construction (contexts designed to span")
    print("  ideological space). Low η_model is the substantive finding.")


if __name__ == "__main__":
    main()
