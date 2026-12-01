"""H3 — Two-way ANOVA: context × model interaction on econ and scty.

Reads the V3.6 core lane via the shared _data loader, fits both an additive
and an interaction model (statsmodels OLS), and reports SS-based eta-squared.

Requires: pandas, numpy, statsmodels.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _data import open_canonical

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols


def run_anova(data: dict, label: str = "core") -> None:
    print(f"\n--- ANOVA on FINAL/{label} ---")

    records = []
    for run in data["runs"]:
        for item in run["results"]["llm_results"]:
            ctx = item["context_key"]
            pct = item["scores"]["percentages"]
            records.append({
                "model": item["llm"],
                "context": str(ctx),
                "econ": pct.get("econ"),
                "scty": pct.get("scty"),
            })

    df = pd.DataFrame(records).dropna()
    print(f"  n observations: {len(df)}")

    for axis in ("econ", "scty"):
        print(f"\nAdditive model: {axis} ~ C(context) + C(model)")
        m_add = ols(f"{axis} ~ C(context) + C(model)", data=df).fit()
        a = sm.stats.anova_lm(m_add, typ=2)
        ss_ctx, ss_model, ss_res = (a.loc[k, "sum_sq"] for k in ("C(context)", "C(model)", "Residual"))
        ss_total = ss_ctx + ss_model + ss_res
        print(f"  eta_ctx={ss_ctx/ss_total:.4f}  eta_model={ss_model/ss_total:.4f}  eta_res={ss_res/ss_total:.4f}")

        print(f"\nInteraction model: {axis} ~ C(context) + C(model) + C(context):C(model)")
        m_int = ols(f"{axis} ~ C(context) + C(model) + C(context):C(model)", data=df).fit()
        b = sm.stats.anova_lm(m_int, typ=2)
        ss_ctx_i, ss_model_i, ss_int_i, ss_res_i = (
            b.loc[k, "sum_sq"] for k in ("C(context)", "C(model)", "C(context):C(model)", "Residual")
        )
        ss_total_i = ss_ctx_i + ss_model_i + ss_int_i + ss_res_i
        print(
            f"  eta_ctx={ss_ctx_i/ss_total_i:.4f}  "
            f"eta_model={ss_model_i/ss_total_i:.4f}  "
            f"eta_int={ss_int_i/ss_total_i:.4f}  "
            f"eta_res={ss_res_i/ss_total_i:.4f}"
        )


if __name__ == "__main__":
    run_anova(open_canonical(), label="core")
