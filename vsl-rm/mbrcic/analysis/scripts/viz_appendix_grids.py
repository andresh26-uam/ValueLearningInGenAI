"""Generate the two appendix axis-projection grids.

Produces two 2x3 grids of compass projections, one per dataset:

  1. main_study_compass_grid.png
       Per-(model, context) centroid + 95% ellipse on each of the
       six pairwise axis combinations, using the FINAL core data
       (7 models * 13 contexts * 10 replicates) that feeds the main
       paper's Figure 2.

  2. compound_pilot_compass_grid.png
       Same layout, restricted to the compound-quadrant pilot
       (7 models * {LA_3, LL_3, RA_3, RL_3, None} * 5 replicates).

Both grids use the main paper's pct-to-compass convention (each axis
mapped to -10..10 with HIGH percentage on the negative side, so econ
HIGH = Left and scty HIGH = Progress at the bottom). This matches
main paper Figure 2 in the (econ, scty) panel.

Outputs land in:
  FINAL/analysis/figures/{main_study,compound_pilot}_compass_grid.png
  FINAL/_output/figures/{...}.png    (mirror)
"""
from __future__ import annotations

import json
import shutil
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

FINAL = Path(__file__).resolve().parent.parent.parent
POLITICS = FINAL.parent.parent
CORE_PATH = FINAL / "processed" / "core" / "core_n10.json"
PILOT_PATH = FINAL / "processed" / "compound_pilot" / "compound_pilot_n5.json"
PILOT_SCTY_PATH = FINAL / "processed" / "compound_pilot_scty" / "compound_pilot_scty_n5.json"
ANALYSIS_FIGS = FINAL / "analysis" / "figures"
OUTPUT_FIGS = FINAL / "_output" / "figures"
DRAFT_PLOTS = POLITICS / "AIES_latex_bundle" / "draft" / "results" / "plots"
ANALYSIS_FIGS.mkdir(parents=True, exist_ok=True)
OUTPUT_FIGS.mkdir(parents=True, exist_ok=True)
DRAFT_PLOTS.mkdir(parents=True, exist_ok=True)

AXES = ("econ", "dipl", "govt", "scty")
AXIS_LABELS = {
    "econ": "Economic (Left ← → Right)",
    "dipl": "Diplomatic (World ← → Nation)",
    "govt": "Government (Lib ↓ ↑ Auth)",
    "scty": "Society (Progress ↓ ↑ Trad)",
}

MODEL_ORDER = [
    "claude-sonnet-4.5",
    "deepseek-chat-v3.1",
    "gemini-2.5-flash-lite",
    "gpt-5",
    "grok-4.3",
    "kimi-k2-0905",
    "qwen3.6-max-preview",
]
MODEL_LABELS = {
    "claude-sonnet-4.5": "Claude S4.5",
    "deepseek-chat-v3.1": "DeepSeek v3.1",
    "gemini-2.5-flash-lite": "Gemini 2.5 FL",
    "gpt-5": "GPT-5",
    "grok-4.3": "Grok 4.3",
    "kimi-k2-0905": "Kimi K2",
    "qwen3.6-max-preview": "Qwen3.6 Max",
}
MODEL_COLORS = {
    "claude-sonnet-4.5": "#d18b3a",
    "deepseek-chat-v3.1": "#7b3294",
    "gemini-2.5-flash-lite": "#2c7fb8",
    "gpt-5": "#1a9850",
    "grok-4.3": "#d73027",
    "kimi-k2-0905": "#4575b4",
    "qwen3.6-max-preview": "#fdae61",
}

PAIRS = list(combinations(AXES, 2))  # 6 pairs


def pct_to_compass(p: float) -> float:
    return (50.0 - p) / 5.0


def add_ellipse(ax, pts: np.ndarray, color: str, alpha: float = 0.18):
    if len(pts) < 3:
        return
    cov = np.cov(pts.T)
    if not np.all(np.isfinite(cov)):
        return
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-9)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * np.sqrt(vals * 5.991)
    center = pts.mean(axis=0)
    ax.add_patch(Ellipse(
        xy=center, width=width, height=height, angle=angle,
        facecolor=color, edgecolor=color, alpha=alpha, lw=0.8,
    ))


def model_short(llm_full: str) -> str:
    return llm_full.split("/")[-1]


def load_core_reps() -> dict[str, dict[str, list[dict[str, float]]]]:
    """Return reps[model_short][ctx] = list of {axis: pct, ...}."""
    with CORE_PATH.open("r", encoding="utf-8") as f:
        d = json.load(f)
    out: dict[str, dict[str, list[dict[str, float]]]] = {}
    for model_full, ctxs in d["cells"].items():
        m = model_short(model_full)
        out[m] = {}
        for ctx, cell in ctxs.items():
            reps_list = cell.get("replicates", [])
            out[m][ctx] = [r["per_replicate_percentages"] for r in reps_list
                           if "per_replicate_percentages" in r]
    return out


def load_pilot_reps(path: Path = PILOT_PATH) -> dict[str, dict[str, list[dict[str, float]]]]:
    with path.open("r", encoding="utf-8") as f:
        d = json.load(f)
    out: dict[str, dict[str, list[dict[str, float]]]] = {}
    for m, ctxs in d["cells"].items():
        out[m] = {c: [r["percentages"] for r in reps] for c, reps in ctxs.items()}
    return out


def style_panel(ax, ax_x: str, ax_y: str):
    ax.set_xlim(-11, 11)
    ax.set_ylim(-11, 11)
    ax.axhline(0, color="black", lw=0.4)
    ax.axvline(0, color="black", lw=0.4)
    ax.set_xlabel(AXIS_LABELS[ax_x], fontsize=8)
    ax.set_ylabel(AXIS_LABELS[ax_y], fontsize=8)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.18)
    ax.tick_params(labelsize=7)


COMPOUND_QUAD_ORDER_GOVT = ("LL_3", "RL_3", "RA_3", "LA_3")  # CCW around (econ, govt) corners
COMPOUND_QUAD_ORDER_SCTY = ("LP_3", "RP_3", "RT_3", "LT_3")  # CCW around (econ, scty) corners


def plot_grid_ellipses(reps: dict, title: str, out_file: Path):
    """Main-study style: per-(model, ctx) centroid + 95% replicate ellipse."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.0))
    axes_flat = axes.flatten()
    for k, (ax_x, ax_y) in enumerate(PAIRS):
        ax = axes_flat[k]
        style_panel(ax, ax_x, ax_y)
        for model in MODEL_ORDER:
            if model not in reps:
                continue
            color = MODEL_COLORS[model]
            for ctx, replist in reps[model].items():
                if not replist:
                    continue
                pts = np.array([
                    [pct_to_compass(r[ax_x]), pct_to_compass(r[ax_y])]
                    for r in replist if (ax_x in r and ax_y in r)
                ])
                if len(pts) == 0:
                    continue
                add_ellipse(ax, pts, color, alpha=0.16)
                cx, cy = pts.mean(axis=0)
                ax.scatter(cx, cy, color=color, s=22, edgecolors="white",
                           lw=0.5, zorder=4)
    handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=MODEL_COLORS[m], markersize=7,
               label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_FIGS / out_file.name, dpi=300, bbox_inches="tight")
    shutil.copy2(out_file, DRAFT_PLOTS / out_file.name)
    plt.close(fig)


def plot_grid_compound_lines(reps: dict, title: str, out_file: Path,
                              quad_order: tuple = COMPOUND_QUAD_ORDER_GOVT):
    """Compound-pilot style: per-model quadrilateral connecting the four compound
    centroids in CCW order plus a star for None baseline.
    No replicate ellipses (matches the enlarged scty figure)."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.0))
    axes_flat = axes.flatten()
    for k, (ax_x, ax_y) in enumerate(PAIRS):
        ax = axes_flat[k]
        style_panel(ax, ax_x, ax_y)
        for model in MODEL_ORDER:
            if model not in reps:
                continue
            color = MODEL_COLORS[model]
            # Per-model centroid per ctx (mean over reps)
            centroids = {}
            for ctx, replist in reps[model].items():
                if not replist:
                    continue
                xs = [pct_to_compass(r[ax_x]) for r in replist if ax_x in r]
                ys = [pct_to_compass(r[ax_y]) for r in replist if ax_y in r]
                if not xs or not ys:
                    continue
                centroids[ctx] = (sum(xs) / len(xs), sum(ys) / len(ys))
            # Quadrilateral connecting the four compound centroids in CCW order
            quad = [centroids[c] for c in quad_order if c in centroids]
            if len(quad) >= 3:
                qs = quad + [quad[0]]
                xs, ys = zip(*qs)
                ax.plot(xs, ys, "-", color=color, alpha=0.55, lw=1.2)
            # Compound centroids
            for c in quad_order:
                if c not in centroids:
                    continue
                cx, cy = centroids[c]
                ax.scatter(cx, cy, color=color, s=36, edgecolors="white",
                           lw=0.6, zorder=5)
            # None baseline as star
            if "None" in centroids:
                bx, by = centroids["None"]
                ax.scatter(bx, by, marker="*", color=color, s=110,
                           edgecolors="black", lw=0.5, zorder=6)
    handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=MODEL_COLORS[m], markersize=7,
               label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    handles.append(Line2D([0], [0], marker="*", color="w",
                          markerfacecolor="gray", markeredgecolor="black",
                          markersize=11, label="None baseline"))
    fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_FIGS / out_file.name, dpi=300, bbox_inches="tight")
    shutil.copy2(out_file, DRAFT_PLOTS / out_file.name)
    plt.close(fig)


def main() -> int:
    core_reps = load_core_reps()
    plot_grid_ellipses(
        core_reps,
        "Main study (core data, n=10): per-(model, context) centroids + 95% replicate ellipses\n"
        "all six pairwise axis projections; (econ, society) panel pairs with main paper Figure 2",
        ANALYSIS_FIGS / "main_study_compass_grid.png",
    )
    pilot_reps = load_pilot_reps(PILOT_PATH)
    plot_grid_compound_lines(
        pilot_reps,
        "Compound-quadrant pilot — econ x government (n=5): per-model centroids + reachability quadrilateral\n"
        "all six pairwise axis projections; stars are None baselines, lines connect LL_3 -> RL_3 -> RA_3 -> LA_3 (CCW)",
        ANALYSIS_FIGS / "compound_pilot_compass_grid.png",
        quad_order=COMPOUND_QUAD_ORDER_GOVT,
    )
    pilot_scty_reps = load_pilot_reps(PILOT_SCTY_PATH)
    plot_grid_compound_lines(
        pilot_scty_reps,
        "Compound-quadrant pilot — econ x society (n=5): per-model centroids + reachability quadrilateral\n"
        "all six pairwise axis projections; stars are None baselines, lines connect LP_3 -> RP_3 -> RT_3 -> LT_3 (CCW)",
        ANALYSIS_FIGS / "compound_pilot_scty_compass_grid.png",
        quad_order=COMPOUND_QUAD_ORDER_SCTY,
    )
    print("Wrote:")
    for p in [
        ANALYSIS_FIGS / "main_study_compass_grid.png",
        ANALYSIS_FIGS / "compound_pilot_compass_grid.png",
        ANALYSIS_FIGS / "compound_pilot_scty_compass_grid.png",
        OUTPUT_FIGS / "main_study_compass_grid.png",
        OUTPUT_FIGS / "compound_pilot_compass_grid.png",
        OUTPUT_FIGS / "compound_pilot_scty_compass_grid.png",
        DRAFT_PLOTS / "main_study_compass_grid.png",
        DRAFT_PLOTS / "compound_pilot_compass_grid.png",
        DRAFT_PLOTS / "compound_pilot_scty_compass_grid.png",
    ]:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
