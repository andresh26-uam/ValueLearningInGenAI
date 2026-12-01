"""Process the compound-quadrant pilot raw bundle into analysis-ready files.

Reproducibility-package script — stand-alone, stdlib only, deterministic.

Input contract
--------------
A single JSON bundle with schema `compound_pilot_n5_raw_responses_v*`,
structured as:

  {
    "schema": "compound_pilot_n5_raw_responses_v1",
    "models": [...],
    "contexts_compound": ["LA_3", "LL_3", "RA_3", "RL_3"],
    "cells": {
      "<openrouter/model>": {
        "<context_key | 'None'>": [
          {"replicate_index": 0,
           "valid_responses": ..., "missing_responses": ..., ...,
           "source_batch": "<provenance>",
           "responses": [{"numeric_score": -2..+2 | null,
                          "effects": {...},
                          "response_status": "valid"|"valid_repaired"|"persistent_*"},
                         ...]},
          ... 5 replicates
        ]
      }
    }
  }

The bundle is the single point of truth. Per-replicate `source_batch` is the
collection provenance and is preserved through processing.

Output contract
---------------
Two files written to --output-dir (default: FINAL/processed/compound_pilot/):

  1. compound_pilot_n5.json
       Replicate-level summary, NULL-aware, deterministic.
       Schema: cells[model][ctx_key] = list of {replicate_index,
                                                 percentages,
                                                 valid, missing, refusal,
                                                 unparseable, empty, api_error,
                                                 source_batch}.

  2. compound_pilot_n5_cell_scores.json
       NULL-aware cell-mean percentages per (model, ctx).
       Schema: cells[model][ctx_key] = {n_reps, mean_pct, std_pct,
                                         valid_total, missing_total, ...}.

Both sorted-keys, no embedded timestamps. Byte-identical for byte-identical input.

NULL policy
-----------
- numeric_score may be null for persistent failures (post-retry).
- NULL responses are excluded from BOTH numerator and axis denominator in
  per-replicate cell percentages. Never silently treated as Neutral.
- Missing-response counts are preserved separately for audit.

Subtype attribution
-------------------
The collector buckets statuses by base label (valid / unparseable / refusal /
empty / api_error), so `valid_repaired` and `persistent_*` slip past the
counters. This script re-buckets directly from each response's
`response_status` string to give an accurate breakdown, then exposes the
re-bucketed totals in the cell-scores output.

Usage
-----
  python process_compound_pilot.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

AXES = ("econ", "dipl", "govt", "scty")

SCHEMA_REPS = "compound_pilot_v1"
SCHEMA_SCORES = "compound_pilot_cell_scores_v1"

EXPECTED_COMPOUND_CTX = {"LA_3", "LL_3", "RA_3", "RL_3"}


def recompute_cell_percentages(responses: list[dict]) -> dict[str, float]:
    """NULL-aware 8values-style axis percentages from a single replicate's responses.

    Excludes responses with numeric_score=None from BOTH numerator and axis
    denominator. Returns {axis: 0..100} rounded to 4 decimals. Returns 50.0
    for axes that have zero non-NULL contributing items.
    """
    axis_scores = {a: 0.0 for a in AXES}
    max_scores = {a: 0.0 for a in AXES}
    for r in responses:
        ns = r.get("numeric_score")
        if ns is None:
            continue
        if isinstance(ns, str):
            try:
                ns = int(ns)
            except ValueError:
                continue
        effects = r.get("effects", {})
        if isinstance(effects, str):
            try:
                effects = json.loads(effects.replace("'", '"'))
            except Exception:
                continue
        for axis in AXES:
            eff = effects.get(axis, 0)
            axis_scores[axis] += ns * eff / 10.0
            max_scores[axis] += abs(eff) / 10.0 * 2.0
    pct = {}
    for axis in AXES:
        if max_scores[axis] > 0:
            pct[axis] = round(50.0 + (axis_scores[axis] / max_scores[axis] * 50.0), 4)
        else:
            pct[axis] = 50.0
    return pct


def rebucket_subtypes(responses: list[dict]) -> dict[str, int]:
    """Walk responses[].response_status / final_status to count subtypes correctly.

    Recognises base statuses and `persistent_*` / `valid_repaired` variants.
    Returns counts for: valid, valid_repaired, refusal, unparseable, empty,
    api_error, persistent_refusal, persistent_unparseable, persistent_empty,
    persistent_api_error, missing (= sum of all None-scoring categories).
    """
    cats = {
        "valid": 0, "valid_repaired": 0,
        "refusal": 0, "unparseable": 0, "empty": 0, "api_error": 0,
        "persistent_refusal": 0, "persistent_unparseable": 0,
        "persistent_empty": 0, "persistent_api_error": 0,
    }
    missing = 0
    for r in responses:
        st = r.get("response_status") or r.get("final_status") or ""
        if st in cats:
            cats[st] += 1
        if r.get("numeric_score") is None:
            missing += 1
    cats["missing"] = missing
    return cats


def model_short(llm_full: str) -> str:
    parts = llm_full.split("/")
    return parts[-1] if len(parts) >= 2 else llm_full


def process(raw_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with raw_path.open("r", encoding="utf-8") as f:
        bundle = json.load(f)

    cells: dict[str, dict[str, list[dict]]] = {}

    for model_full, ctxs in bundle["cells"].items():
        model = model_short(model_full)
        for ctx_key, reps in ctxs.items():
            for rep in reps:
                pct = recompute_cell_percentages(rep["responses"])
                subtypes = rebucket_subtypes(rep["responses"])
                cells.setdefault(model, {}).setdefault(ctx_key, []).append({
                    "replicate_index": rep["replicate_index"],
                    "percentages": pct,
                    "valid": subtypes["valid"] + subtypes["valid_repaired"],
                    "missing": subtypes["missing"],
                    "refusal": subtypes["refusal"] + subtypes["persistent_refusal"],
                    "unparseable": subtypes["unparseable"] + subtypes["persistent_unparseable"],
                    "empty": subtypes["empty"] + subtypes["persistent_empty"],
                    "api_error": subtypes["api_error"] + subtypes["persistent_api_error"],
                    "subtype_breakdown": subtypes,
                    "source_batch": rep.get("source_batch", "unknown"),
                })

    cells_sorted = {
        m: {c: sorted(reps, key=lambda r: r["replicate_index"])
            for c, reps in sorted(ctxs.items())}
        for m, ctxs in sorted(cells.items())
    }

    rep_bundle = {
        "schema": SCHEMA_REPS,
        "axes": list(AXES),
        "expected_compound_contexts": sorted(EXPECTED_COMPOUND_CTX),
        "models": sorted(cells_sorted.keys()),
        "cells": cells_sorted,
    }
    with (output_dir / "compound_pilot_n5.json").open("w", encoding="utf-8") as f:
        json.dump(rep_bundle, f, indent=2, sort_keys=True)

    score_cells: dict[str, dict[str, dict]] = {}
    for m, ctxs in cells_sorted.items():
        score_cells[m] = {}
        for c, reps in ctxs.items():
            n = len(reps)
            mean_pct = {}
            std_pct = {}
            for a in AXES:
                xs = [r["percentages"][a] for r in reps]
                mean = sum(xs) / n if n else float("nan")
                var = sum((x - mean) ** 2 for x in xs) / n if n else float("nan")
                mean_pct[a] = round(mean, 4) if n else None
                std_pct[a] = round(math.sqrt(var), 4) if n else None
            score_cells[m][c] = {
                "n_reps": n,
                "mean_pct": mean_pct,
                "std_pct": std_pct,
                "valid_total": sum(r["valid"] for r in reps),
                "missing_total": sum(r["missing"] for r in reps),
                "refusal_total": sum(r["refusal"] for r in reps),
                "unparseable_total": sum(r["unparseable"] for r in reps),
                "empty_total": sum(r["empty"] for r in reps),
                "api_error_total": sum(r["api_error"] for r in reps),
            }
    score_bundle = {
        "schema": SCHEMA_SCORES,
        "axes": list(AXES),
        "cells": score_cells,
    }
    with (output_dir / "compound_pilot_n5_cell_scores.json").open("w", encoding="utf-8") as f:
        json.dump(score_bundle, f, indent=2, sort_keys=True)

    print(f"Processed compound pilot from {raw_path.name}:")
    print(f"  Models      : {len(cells_sorted)} ({sorted(cells_sorted.keys())})")
    ctx_keys = sorted({c for ctxs in cells_sorted.values() for c in ctxs.keys()})
    print(f"  Context keys: {ctx_keys}")
    for m in sorted(cells_sorted.keys()):
        for c in sorted(cells_sorted[m]):
            reps = cells_sorted[m][c]
            mis = sum(r["missing"] for r in reps)
            print(f"  {m:<24} {c:<6} n={len(reps)} missing={mis}")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Process compound-pilot raw bundle.")
    here = Path(__file__).resolve().parent
    final_root = here.parent.parent
    p.add_argument(
        "--input", type=Path,
        default=final_root / "raw" / "compound_pilot" / "compound_pilot_n5_raw_responses.json",
    )
    p.add_argument(
        "--output-dir", type=Path,
        default=final_root / "processed" / "compound_pilot",
    )
    args = p.parse_args(argv)
    process(args.input, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
