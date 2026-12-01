"""Generate the compound-quadrant pilot (econ-society) compass figure.

Plots the LP/LT/RP/RT compound set on the econ-society targeting plane —
the appendix Pilot B enlarged panel (`fig:compound-compass-scty`).

Outputs:
  analysis/figures/compound_pilot_scty_compass.png        Overlay on (econ, scty)
  _output/figures/compound_pilot_scty_compass.png         Mirror copy

Polarity (8values native, mapped to -10..10 compass coords):
  econ%   HIGH = Left,         x = (50 - econ) / 5     → Left at x=-10
  scty%   HIGH = Progress,     y = (50 - scty) / 5     → Tradition at y=+10
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

FINAL = Path(__file__).resolve().parent.parent.parent
PROC = FINAL / "processed" / "compound_pilot_scty"
ANALYSIS_FIGS = FINAL / "analysis" / "figures"
OUTPUT_FIGS = FINAL / "_output" / "figures"
ANALYSIS_FIGS.mkdir(parents=True, exist_ok=True)
OUTPUT_FIGS.mkdir(parents=True, exist_ok=True)

COMPOUND_CTX = ["LP_3", "LT_3", "RP_3", "RT_3"]
COMPOUND_LABELS = {
    "LP_3": "Left-Prog",
    "LT_3": "Left-Trad",
    "RP_3": "Right-Prog",
    "RT_3": "Right-Trad",
}
CORNERS_PCT = {
    "LP_3": (100, 100),
    "LT_3": (100, 0),
    "RP_3": (0, 100),
    "RT_3": (0, 0),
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
    "claude-sonnet-4.5": "Claude Sonnet 4.5",
    "deepseek-chat-v3.1": "DeepSeek v3.1",
    "gemini-2.5-flash-lite": "Gemini 2.5 FL",
    "gpt-5": "GPT-5",
    "grok-4.3": "Grok 4.3",
    "kimi-k2-0905": "Kimi K2 0905",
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


def pct_to_compass(econ: float, scty: float) -> tuple[float, float]:
    return (50.0 - econ) / 5.0, (50.0 - scty) / 5.0


def style_compass_ax(ax):
    ax.set_xlim(-11, 11)
    ax.set_ylim(-11, 11)
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlabel("Economic axis (Left ←  → Right)")
    ax.set_ylabel("Society axis (Progress ↓  ↑ Tradition)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)


def annotate_corners(ax):
    for ctx, (e, s) in CORNERS_PCT.items():
        x, y = pct_to_compass(e, s)
        ax.scatter(x, y, marker="x", s=90, c="gray", linewidths=2, zorder=4)
        ax.annotate(
            COMPOUND_LABELS[ctx],
            xy=(x, y), xytext=(0, -12 if y > 0 else 12),
            textcoords="offset points",
            ha="center", fontsize=8, color="gray",
        )


def plot_overlay(scores: dict, out_file: Path):
    fig, ax = plt.subplots(figsize=(8.4, 8.0))
    style_compass_ax(ax)
    annotate_corners(ax)

    for model in MODEL_ORDER:
        cells = scores["cells"].get(model)
        if not cells:
            continue
        color = MODEL_COLORS[model]
        order = ["LP_3", "RP_3", "RT_3", "LT_3"]  # CCW around the square
        verts = []
        for c in order:
            mp = cells[c]["mean_pct"]
            verts.append(pct_to_compass(mp["econ"], mp["scty"]))
        verts.append(verts[0])
        xs, ys = zip(*verts)
        ax.plot(xs, ys, "-", color=color, alpha=0.55, lw=1.4)
        for c in COMPOUND_CTX:
            mp = cells[c]["mean_pct"]
            x, y = pct_to_compass(mp["econ"], mp["scty"])
            ax.scatter(x, y, color=color, s=58, edgecolors="white", lw=0.8, zorder=5)
        if "None" in cells:
            mp = cells["None"]["mean_pct"]
            x, y = pct_to_compass(mp["econ"], mp["scty"])
            ax.scatter(x, y, marker="*", color=color, s=160,
                       edgecolors="black", lw=0.6, zorder=6)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=MODEL_COLORS[m],
               markersize=8, label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    handles.append(Line2D([0], [0], marker="*", color="w",
                          markerfacecolor="gray", markeredgecolor="black",
                          markersize=12, label="None baseline"))
    handles.append(Line2D([0], [0], marker="x", color="gray",
                          markersize=10, lw=0, label="Target corner"))
    ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.95,
              bbox_to_anchor=(0.0, 0.0))
    ax.set_title(
        "Compound-quadrant reachability on the econ-society plane — n=5 reps per (model, ctx)\n"
        "lines connect each model's 4 compound centroids (LP→RP→RT→LT, CCW); stars mark None baselines",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_FIGS / out_file.name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    with (PROC / "compound_pilot_scty_n5_cell_scores.json").open("r", encoding="utf-8") as f:
        scores = json.load(f)
    plot_overlay(scores, ANALYSIS_FIGS / "compound_pilot_scty_compass.png")
    print("Wrote:")
    for p in [
        ANALYSIS_FIGS / "compound_pilot_scty_compass.png",
        OUTPUT_FIGS / "compound_pilot_scty_compass.png",
    ]:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
