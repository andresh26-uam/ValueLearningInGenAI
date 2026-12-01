"""Process the V3.6 R3 ablation raw batches into analysis-ready clean files.

Reproducibility-package script — stand-alone, stdlib only, deterministic.

Input contract
--------------
A directory containing one subfolder per sublane:

    <input-dir>/r3_e1_length/batch_results*.json
    <input-dir>/r3_e2_temp/batch_results*.json
    <input-dir>/r3_e3_refusal/batch_results*.json

Each batch file is the standard `experiment-batch` output schema.

Output contract
---------------
Two files in --output-dir:

  1. r3_ablations_clean.json         : sublane → (model|context) → replicates
  2. r3_ablations_cell_scores.json   : per-replicate NULL-aware percentages
                                       (each carries `sublane` field)

R3 e3 refusal-pilot uses a softened system prompt that explicitly permits
"REFUSE" as a valid answer. NULLs in e3 are the experimental observation
(refusal behavior), not transient failures. They are preserved as NULL and
NOT subjected to repair retry.

Determinism: sorted keys, no embedded timestamps.

Usage
-----
    python process_r3_ablations.py --input-dir <dir> --output-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

AXES = ("econ", "dipl", "govt", "scty")
SCHEMA_REPS = "v36_r3_ablations_clean_v2"
SCHEMA_SCORES = "v36_r3_ablations_cell_scores_v2"
EXPECTED_SUBLANES = {"r3_e1_length", "r3_e2_temp", "r3_e3_refusal"}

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


def recompute(responses: list[dict]) -> tuple[dict[str, float], dict[str, int]]:
    axis_scores = {a: 0.0 for a in AXES}
    max_scores = {a: 0.0 for a in AXES}
    counts = defaultdict(int)
    for r in responses:
        s, status = classify_response(r)
        counts[status] += 1
        if s is None:
            continue
        eff = r.get("effects", {})
        for axis, e in eff.items():
            axis_scores[axis] += s * e / 10
            max_scores[axis] += abs(e) / 10 * 2
    pcts = {}
    for axis in AXES:
        if max_scores[axis] > 0:
            pcts[axis] = round(50 + (axis_scores[axis] / max_scores[axis] * 50), 2)
        else:
            pcts[axis] = 50.0
    return pcts, dict(counts)


def discover_batches(input_dir: Path) -> dict[str, list[Path]]:
    """Returns {sublane: [batch_file, ...]}."""
    out: dict[str, list[Path]] = {}
    for sub in sorted(input_dir.iterdir()):
        if not sub.is_dir() or sub.name not in EXPECTED_SUBLANES:
            continue
        out[sub.name] = sorted(sub.glob("batch_results*.json"))
    if not out:
        raise ValueError(f"No R3 sublane subdirs found under {input_dir}")
    return out


def process(input_dir: Path) -> tuple[dict, dict]:
    sublane_files = discover_batches(input_dir)

    sublane_reps: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    cell_scores: list[dict] = []

    for sublane, files in sublane_files.items():
        for f in files:
            d = json.loads(f.read_text())
            for run in d.get("runs", []):
                run_idx = run.get("run_number")
                for cell in run.get("results", {}).get("llm_results", []):
                    model = cell.get("llm")
                    ctx = cell.get("context_key") or "None"
                    key = f"{model}|{ctx}"
                    pcts, counts = recompute(cell.get("responses", []))
                    valid = counts.get("valid", 0)
                    missing = sum(v for k, v in counts.items() if k != "valid")
                    sublane_reps[sublane][key].append({
                        "model": model,
                        "context_key": ctx,
                        "run_idx": run_idx,
                        "valid_responses": valid,
                        "missing_responses": missing,
                        "refusal_responses": counts.get("refusal", 0),
                        "unparseable_responses": counts.get("unparseable", 0),
                        "api_error_responses": counts.get("api_error", 0),
                        "suspicious_neutral_prose_responses": counts.get("suspicious_neutral_prose", 0),
                        "per_replicate_percentages": pcts,
                    })
                    cell_scores.append({
                        "sublane": sublane,
                        "model": model,
                        "context_key": ctx,
                        "run_idx": run_idx,
                        "scores_clean": {"percentages": pcts},
                        "valid_responses": valid,
                        "missing_responses": missing,
                    })

    reps_doc = {
        "schema": SCHEMA_REPS,
        "sublanes": {
            lane: {
                key: {"n": len(reps), "replicates": sorted(reps, key=lambda r: r["run_idx"])}
                for key, reps in sorted(cells.items())
            }
            for lane, cells in sorted(sublane_reps.items())
        },
    }
    cell_scores.sort(key=lambda c: (c["sublane"], c["model"], c["context_key"], c["run_idx"]))
    scores_doc = {
        "schema": SCHEMA_SCORES,
        "n_cells": len(cell_scores),
        "cells": cell_scores,
    }
    return reps_doc, scores_doc


def write_json_deterministic(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Process V3.6 R3 ablation raw batches → clean cell scores.")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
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
    write_json_deterministic(args.output_dir / "r3_ablations_clean.json", reps_doc)
    write_json_deterministic(args.output_dir / "r3_ablations_cell_scores.json", scores_doc)

    print(f"WROTE {args.output_dir / 'r3_ablations_clean.json'}")
    print(f"WROTE {args.output_dir / 'r3_ablations_cell_scores.json'} ({scores_doc['n_cells']} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
