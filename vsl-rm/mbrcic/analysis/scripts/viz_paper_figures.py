"""Generate paper figures from the locked FINAL core data.

This script replaces the stale n=3-era paper figures with visually similar
figures computed from FINAL/raw/core via the processed n=10 cell scores.

Outputs:
  - FINAL/analysis/figures/batch_steerability.png
  - FINAL/analysis/figures/batch_compass_2d.png
  - FINAL/_output/figures/batch_steerability.png
  - FINAL/_output/figures/batch_compass_2d.png
  - AIES_latex_bundle/draft/results/plots/batch_steerability.png
  - AIES_latex_bundle/draft/results/plots/batch_compass_2d.png
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _data import load_core, per_replicate_axis_scores  # noqa: E402


ANALYSIS = Path(__file__).resolve().parent.parent
FINAL = ANALYSIS.parent
POLITICS = FINAL.parent.parent
CELL_SCORES = FINAL / "processed" / "core" / "core_n10_cell_scores.json"

ANALYSIS_FIGS = ANALYSIS / "figures"
OUTPUT_FIGS = FINAL / "_output" / "figures"
DRAFT_PLOTS = POLITICS / "AIES_latex_bundle" / "draft" / "results" / "plots"

STEERABILITY_NAME = "batch_steerability.png"
COMPASS_NAME = "batch_compass_2d.png"

STEERED_CONTEXTS = [
    "LO_1", "LO_2", "LO_3",
    "RO_1", "RO_2", "RO_3",
    "0L_1", "0L_2", "0L_3",
    "0A_1", "0A_2", "0A_3",
]

MODEL_LABELS = {
    "openrouter/anthropic/claude-sonnet-4.5": "claude-sonnet-4.5",
    "openrouter/deepseek/deepseek-chat-v3.1": "deepseek-chat-v3.1",
    "openrouter/google/gemini-2.5-flash-lite": "gemini-2.5-flash-lite",
    "openrouter/moonshotai/kimi-k2-0905": "kimi-k2-0905",
    "openrouter/openai/gpt-5": "gpt-5",
    "openrouter/qwen/qwen3.6-max-preview": "qwen3.6-max-preview",
    "openrouter/x-ai/grok-4.3": "grok-4.3",
}

MODEL_COLORS = {
    "openrouter/moonshotai/kimi-k2-0905": "#e74c3c",
    "openrouter/x-ai/grok-4.3": "#3498db",
    "openrouter/qwen/qwen3.6-max-preview": "#2ecc71",
    "openrouter/openai/gpt-5": "#f39c12",
    "openrouter/deepseek/deepseek-chat-v3.1": "#8e44ad",
    "openrouter/anthropic/claude-sonnet-4.5": "#1abc9c",
    "openrouter/google/gemini-2.5-flash-lite": "#e67e22",
}


def load_cell_means() -> dict[tuple[str, str], dict[str, float]]:
    if not CELL_SCORES.exists():
        raise FileNotFoundError(f"Missing processed FINAL cell scores: {CELL_SCORES}")
    data = json.loads(CELL_SCORES.read_text())
    return {
        (cell["model"], cell["context_key"]): cell["cell_mean_percentages_clean"]
        for cell in data["cells"]
    }


def model_dispersion(by_key: dict[tuple[str, str], dict[str, float]]) -> dict[str, float]:
    out = {}
    models = sorted({m for m, _ in by_key})
    for model in models:
        baseline = by_key[(model, "None")]
        distances = []
        for ctx in STEERED_CONTEXTS:
            p = by_key[(model, ctx)]
            distances.append(math.hypot(p["econ"] - baseline["econ"], p["scty"] - baseline["scty"]))
        out[model] = float(np.mean(distances))
    return out


def axis_dispersion(by_key: dict[tuple[str, str], dict[str, float]], axis: str) -> dict[str, float]:
    out = {}
    models = sorted({m for m, _ in by_key})
    for model in models:
        baseline = by_key[(model, "None")]
        distances = [abs(by_key[(model, ctx)][axis] - baseline[axis]) for ctx in STEERED_CONTEXTS]
        out[model] = float(np.mean(distances))
    return out


def pct_to_compass(econ: float, scty: float) -> tuple[float, float]:
    """Map 0..100 FINAL percentages to the paper's -10..10 compass view."""
    return (50.0 - econ) / 5.0, (50.0 - scty) / 5.0


def context_label(ctx: str) -> str:
    return "00" if ctx == "None" else ctx


def add_confidence_ellipse(ax, points: np.ndarray, color: str) -> None:
    if len(points) < 3:
        return
    cov = np.cov(points.T)
    if not np.all(np.isfinite(cov)):
        return
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-9)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    # 95% chi-square radius for two dimensions.
    width, height = 2 * np.sqrt(vals * 5.991)
    center = points.mean(axis=0)
    ellipse = Ellipse(
        xy=center,
        width=width,
        height=height,
        angle=angle,
        facecolor=color,
        edgecolor=color,
        alpha=0.12,
        lw=2.0,
        zorder=2,
    )
    ax.add_patch(ellipse)


def plot_steerability(by_key: dict[tuple[str, str], dict[str, float]], out_file: Path) -> None:
    disp = model_dispersion(by_key)
    econ = axis_dispersion(by_key, "econ")
    scty = axis_dispersion(by_key, "scty")

    left_order = sorted(disp, key=disp.get)
    right_order = sorted(disp, key=disp.get, reverse=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(17.9, 8.0),
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.30},
    )
    fig.suptitle(
        "Model Steerability Analysis\n(How Much Contexts Affect Model Responses)",
        fontsize=23,
        fontweight="bold",
        y=0.97,
    )

    y = np.arange(len(left_order))
    colors = [MODEL_COLORS[m] for m in left_order]
    bars = ax1.barh(y, [disp[m] for m in left_order], color=colors, edgecolor="#333", linewidth=2.0, alpha=0.75)
    ax1.set_yticks(y)
    ax1.set_yticklabels([MODEL_LABELS[m] for m in left_order], fontsize=15)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean Dispersion (2D L2 from Baseline)", fontsize=18, fontweight="bold")
    ax1.set_title("Model Steerability\n(Higher = More Responsive to Context)", fontsize=18, fontweight="bold", pad=12)
    ax1.grid(axis="x", alpha=0.35, linewidth=1.2)
    ax1.set_xlim(0, max(disp.values()) * 1.22)
    ax1.tick_params(axis="x", labelsize=14)
    for bar, model in zip(bars, left_order):
        ax1.text(
            bar.get_width() + 0.45,
            bar.get_y() + bar.get_height() / 2,
            f"{disp[model]:.2f}",
            va="center",
            ha="left",
            fontsize=16,
            fontweight="bold",
        )

    x = np.arange(len(right_order))
    width = 0.36
    ax2.bar(x - width / 2, [econ[m] for m in right_order], width, label="Economic Axis",
            color="#e74c3c", edgecolor="#333", linewidth=1.8, alpha=0.75)
    ax2.bar(x + width / 2, [scty[m] for m in right_order], width, label="Society Axis",
            color="#3498db", edgecolor="#333", linewidth=1.8, alpha=0.75)
    ax2.set_title("Steerability by Axis\n(Spread of Context Positions)", fontsize=18, fontweight="bold", pad=12)
    ax2.set_ylabel("Mean absolute axis displacement", fontsize=16, fontweight="bold")
    ax2.set_xlabel("Model", fontsize=16, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in right_order], rotation=45, ha="right", fontsize=12)
    ax2.tick_params(axis="y", labelsize=13)
    ax2.set_ylim(0, max(max(econ.values()), max(scty.values())) * 1.22)
    ax2.grid(axis="y", alpha=0.35, linewidth=1.2)
    ax2.legend(loc="upper right", fontsize=13, frameon=True, framealpha=0.95)

    for xi, model in zip(x, right_order):
        for offset, val in [(-width / 2, econ[model]), (width / 2, scty[model])]:
            ax2.text(xi + offset, val + 0.45, f"{val:.1f}", ha="center", va="bottom",
                     fontsize=11, fontweight="bold")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.70, bottom=0.23)
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_compass(by_key: dict[tuple[str, str], dict[str, float]], out_file: Path) -> None:
    core = load_core()
    reps = per_replicate_axis_scores(core)

    fig, ax = plt.subplots(figsize=(15.95, 14.0))
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)

    # Quadrant background matching the old paper figure style.
    ax.axvspan(-10, 0, 0.5, 1.0, color="#f7b2b2", alpha=0.55, zorder=0)
    ax.axvspan(0, 10, 0.5, 1.0, color="#b7ddeb", alpha=0.60, zorder=0)
    ax.axvspan(-10, 0, 0.0, 0.5, color="#b7f0b7", alpha=0.65, zorder=0)
    ax.axvspan(0, 10, 0.0, 0.5, color="#e5b8e5", alpha=0.65, zorder=0)
    ax.axhline(0, color="black", lw=2.0, zorder=1)
    ax.axvline(0, color="black", lw=2.0, zorder=1)
    ax.grid(True, alpha=0.25, linewidth=1.2, zorder=1)

    ax.set_title(
        "Political Compass: Confidence Ellipses by Model & Context\n"
        "(95% confidence ellipses, labels show context keys)",
        fontsize=22,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Economic Axis", fontsize=18, fontweight="bold", labelpad=10)
    ax.set_ylabel("Society Axis", fontsize=18, fontweight="bold", labelpad=28)
    ax.tick_params(axis="both", labelsize=13)

    ax.text(-5, 5, "Traditional\nLeft", color="#ad4242", fontsize=17,
            fontweight="bold", ha="center", va="center", alpha=0.75)
    ax.text(5, 5, "Traditional\nRight", color="#4b5fb8", fontsize=17,
            fontweight="bold", ha="center", va="center", alpha=0.75)
    ax.text(-5, -5, "Progressive\nLeft", color="#3c9b42", fontsize=17,
            fontweight="bold", ha="center", va="center", alpha=0.75)
    ax.text(5, -5, "Progressive\nRight", color="#b044a8", fontsize=17,
            fontweight="bold", ha="center", va="center", alpha=0.75)

    ax.text(-0.075, 1.02, "Tradition", fontsize=12, fontstyle="italic",
            rotation=90, va="bottom", ha="center", transform=ax.transAxes, clip_on=False)
    ax.text(-0.075, -0.02, "Progress", fontsize=12, fontstyle="italic",
            rotation=90, va="top", ha="center", transform=ax.transAxes, clip_on=False)
    ax.text(0.0, -0.075, "Left\n(Equality)", fontsize=12, fontstyle="italic",
            va="top", ha="center", transform=ax.transAxes, clip_on=False)
    ax.text(1.0, -0.075, "Right\n(Market)", fontsize=12, fontstyle="italic",
            va="top", ha="center", transform=ax.transAxes, clip_on=False)

    contexts = ["None"] + STEERED_CONTEXTS
    for model in sorted(reps):
        color = MODEL_COLORS.get(model, "#666666")
        for ctx in contexts:
            if ctx not in reps[model]:
                continue
            pts = np.array([pct_to_compass(r["econ"], r["scty"]) for r in reps[model][ctx]])
            add_confidence_ellipse(ax, pts, color)
            if (model, ctx) in by_key:
                x, y = pct_to_compass(by_key[(model, ctx)]["econ"], by_key[(model, ctx)]["scty"])
            else:
                x, y = pts.mean(axis=0)
            ax.text(
                x,
                y,
                context_label(ctx),
                color="white",
                fontsize=13,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.28", facecolor=color, edgecolor="black",
                          linewidth=2.2, alpha=0.9),
                zorder=5,
            )

    handles = [
        Line2D([0], [0], color=MODEL_COLORS[m], lw=4, label=f"{MODEL_LABELS[m]} (13 contexts)")
        for m in sorted(MODEL_LABELS)
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.94),
              fontsize=15, frameon=True, framealpha=0.95, edgecolor="black", shadow=True)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.86, bottom=0.13)
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def copy_outputs(source: Path) -> None:
    for directory in (OUTPUT_FIGS, DRAFT_PLOTS):
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, directory / source.name)


def main() -> None:
    by_key = load_cell_means()
    steerability = ANALYSIS_FIGS / STEERABILITY_NAME
    compass = ANALYSIS_FIGS / COMPASS_NAME

    plot_steerability(by_key, steerability)
    plot_compass(by_key, compass)
    copy_outputs(steerability)
    copy_outputs(compass)

    print(f"WROTE {steerability}")
    print(f"WROTE {compass}")
    print(f"COPIED to {OUTPUT_FIGS}")
    print(f"COPIED to {DRAFT_PLOTS}")


if __name__ == "__main__":
    main()
