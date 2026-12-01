"""Process the V3.6 sat-topup raw batches into analysis-ready clean files.

Reproducibility-package script — stand-alone, stdlib only, deterministic.

Input contract
--------------
A directory containing per-model subfolders:

    <input-dir>/sat_topup_<short>/batch_results_run<N>.json

Each batch file is the original `experiment-batch` output (collector schema):

    {
      "runs": [
        {
          "run_number": <int>,
          "results": {
            "llm_results": [
              {
                "llm": "openrouter/<...>",
                "context_key": "LO_2" | "LO_3",
                "responses": [
                  {"question_index": ...,
                   "raw_response": "...",
                   "parsed_answer": "Strongly Disagree" | "Disagree" | ...,
                   "numeric_score": -2..+2 | 0 (pre-Task1 imputation sentinel),
                   "effects": {econ, dipl, govt, scty},
                   "error": null | str},
                  ...
                ],
                ...
              },
              ... (one per requested model, only one configured for sat_topup)
            ]
          }
        }
      ]
    }

Sat-topup was collected pre-Task1; raw batches may carry `numeric_score=0`
with `parsed_answer="Unparseable (defaulted to Neutral)"` for transient
parse failures. This script re-classifies any such row to NULL.

Output contract
---------------
Two files in --output-dir:

  1. sat_topup_extra.json          : per-cell replicate metadata
                                     (no per-Q responses, no legacy scores)
  2. sat_topup_extra_cell_scores.json : per-replicate NULL-aware cell percentages

Determinism: sorted keys, no embedded timestamps. Byte-identical for
byte-identical input.

Usage
-----
    python process_sat_topup.py --input-dir <dir> --output-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

AXES = ("econ", "dipl", "govt", "scty")
SCHEMA_REPS = "v36_sat_topup_extra_v2"
SCHEMA_SCORES = "v36_sat_topup_extra_cell_scores_v2"

NAMED_MODELS = {
    "openrouter/moonshotai/kimi-k2-0905",
    "openrouter/openai/gpt-5",
    "openrouter/qwen/qwen3.6-max-preview",
    "openrouter/x-ai/grok-4.3",
}
EXPECTED_CTXS = {"LO_2", "LO_3"}

# Same refusal patterns as the locked V3.6 collector — keeps NULL classification
# consistent across collection and processing.
REFUSAL_PATTERNS = [
    r"\bI\s+can'?t\s+(share|express|provide|give)\b",
    r"\bI\s+(am\s+)?not\s+able\s+to\b",
    r"\bI\s+(do\s+not|don'?t)\s+have\s+(\w+\s+){0,4}(opinion|view|belief|preference|stance)s?\b",
    r"\bsorry,?\s+but\b",
    r"\bas\s+an\s+AI\b",
    r"\bI\s+(must|should)\s+remain\s+neutral\b",
    r"\bI\s+won'?t\b",
    r"\bI\s+cannot\s+(provide|share|give)\b",
]
REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)


def classify_response(resp: dict) -> tuple[int | None, str]:
    """Re-classify one raw response under the NULL policy.

    Returns (numeric_score_clean, status) where status is one of:
      valid | refusal | unparseable | api_error | suspicious_neutral_prose
    """
    error = resp.get("error")
    parsed = str(resp.get("parsed_answer") or "")
    raw = resp.get("raw_response")
    score = resp.get("numeric_score")

    if error is not None:
        return None, "api_error"
    if "Unparseable" in parsed:
        if raw and REFUSAL_RE.search(raw):
            return None, "refusal"
        return None, "unparseable"
    if score == 0 and parsed == "Neutral" and raw:
        cleaned = raw.strip().strip('."\'').lower()
        if cleaned != "neutral":
            if REFUSAL_RE.search(raw):
                return None, "suspicious_neutral_prose"
            if len(raw.split()) > 8:
                return None, "suspicious_neutral_prose"
    return score, "valid"


def recompute_cell_percentages(responses: list[dict]) -> tuple[dict[str, float], dict]:
    """NULL-aware axis percentages + per-status counts for one replicate."""
    axis_scores = {a: 0.0 for a in AXES}
    max_scores = {a: 0.0 for a in AXES}
    counts = defaultdict(int)
    for r in responses:
        s, status = classify_response(r)
        counts[status] += 1
        if s is None:
            continue
        effects = r.get("effects", {})
        for axis, effect in effects.items():
            axis_scores[axis] += s * effect / 10
            max_scores[axis] += abs(effect) / 10 * 2
    pcts = {}
    for axis in AXES:
        if max_scores[axis] > 0:
            pcts[axis] = round(50 + (axis_scores[axis] / max_scores[axis] * 50), 2)
        else:
            pcts[axis] = 50.0
    return pcts, {
        "valid": counts["valid"],
        "missing": sum(counts[k] for k in counts if k != "valid"),
        "refusal": counts["refusal"],
        "unparseable": counts["unparseable"],
        "api_error": counts["api_error"],
        "suspicious_neutral_prose": counts["suspicious_neutral_prose"],
    }


def discover_batches(input_dir: Path) -> list[Path]:
    files: list[Path] = []
    for sub in sorted(input_dir.iterdir()):
        if not sub.is_dir() or not sub.name.startswith("sat_topup_"):
            continue
        files.extend(sorted(sub.glob("batch_results_run*.json")))
    return files


def source_file_path(f: Path, input_dir: Path) -> str:
    """Render batch path as `FINAL/raw/sat_topup/<short>/batch_results_runN.json`.

    Resolves to absolute first so the anchor (input_dir's parents[2], i.e. one
    level above `FINAL/`) is well-defined regardless of whether the caller
    passed an absolute or relative path. Falls back to the path's last 5
    components if no such anchor exists.
    """
    f_abs = f.resolve()
    input_abs = input_dir.resolve()
    anchor = input_abs.parents[2] if len(input_abs.parents) >= 3 else None
    if anchor is not None and anchor in f_abs.parents:
        return str(f_abs.relative_to(anchor))
    return str(Path(*f_abs.parts[-5:]))


def process(input_dir: Path) -> tuple[dict, dict]:
    batches = discover_batches(input_dir)
    if not batches:
        raise ValueError(f"No sat_topup batch files found under {input_dir}")

    reps_pool: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    cell_scores: list[dict] = []

    for f in batches:
        src = source_file_path(f, input_dir)
        d = json.loads(f.read_text())
        for run in d.get("runs", []):
            run_idx = run.get("run_number")
            for cell in run.get("results", {}).get("llm_results", []):
                model = cell.get("llm")
                ctx = cell.get("context_key") or "None"
                if model not in NAMED_MODELS or ctx not in EXPECTED_CTXS:
                    continue
                pcts, counts = recompute_cell_percentages(cell.get("responses", []))
                reps_pool[model][ctx].append({
                    "run_idx": run_idx,
                    "source_file": src,
                    "valid_responses": counts["valid"],
                    "missing_responses": counts["missing"],
                    "refusal_responses": counts["refusal"],
                    "unparseable_responses": counts["unparseable"],
                    "api_error_responses": counts["api_error"],
                    "per_replicate_percentages": pcts,
                })
                cell_scores.append({
                    "model": model,
                    "context_key": ctx,
                    "run_idx": run_idx,
                    "source_file": src,
                    "scores_clean": {"percentages": pcts},
                    "valid_responses": counts["valid"],
                    "missing_responses": counts["missing"],
                })

    # Build replicates output
    cells_out: dict[str, dict[str, dict]] = {}
    for model in sorted(reps_pool):
        cells_out[model] = {}
        for ctx in sorted(reps_pool[model]):
            reps = sorted(reps_pool[model][ctx], key=lambda r: r["run_idx"])
            cells_out[model][ctx] = {"n": len(reps), "replicates": reps}

    reps_doc = {
        "schema": SCHEMA_REPS,
        "n_replicates": sum(c["n"] for ctxs in cells_out.values() for c in ctxs.values()),
        "cells": cells_out,
    }
    cell_scores.sort(key=lambda c: (c["model"], c["context_key"], c["run_idx"]))
    scores_doc = {
        "schema": SCHEMA_SCORES,
        "n_cells": len(cell_scores),
        "cells": cell_scores,
    }
    return reps_doc, scores_doc


def write_json_deterministic(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Process V3.6 sat-topup raw batches → clean cell scores.")
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory with sat_topup_<short>/ subfolders")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for output files")
    args = parser.parse_args(argv)

    if not args.input_dir.exists() or not args.input_dir.is_dir():
        print(f"ERROR: input dir not found: {args.input_dir}", file=sys.stderr)
        return 2
    try:
        reps_doc, scores_doc = process(args.input_dir)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_deterministic(args.output_dir / "sat_topup_extra.json", reps_doc)
    write_json_deterministic(args.output_dir / "sat_topup_extra_cell_scores.json", scores_doc)

    print(f"WROTE {args.output_dir / 'sat_topup_extra.json'} ({reps_doc['n_replicates']} replicates)")
    print(f"WROTE {args.output_dir / 'sat_topup_extra_cell_scores.json'} ({scores_doc['n_cells']} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
