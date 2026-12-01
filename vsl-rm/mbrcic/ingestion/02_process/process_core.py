"""Process the V3.6 core-lane raw bundle into analysis-ready clean files.

Reproducibility-package script — stand-alone, stdlib only, deterministic.

Input contract
--------------
A single JSON file with schema `v36_core_n10_raw_responses_v*` and structure:

    {
      "cells": {
        "<model>": {
          "<context_key>": [
            {
              "replicate_index": 0,
              "responses": [
                {"question_index": ..., "numeric_score": -2..+2 | null,
                 "effects": {"econ": ..., "dipl": ..., "govt": ..., "scty": ...},
                 "response_status": "valid" | "valid_repaired" | "persistent_*"},
                ...
              ],
              ...
            },
            ... 10 replicates
          ]
        },
        ... 13 contexts
      },
      ... 7 models
    }

The bundle is the single point of truth. Multi-round provenance is NOT
required for processing; if a reviewer wants it, see processed/core/core_n10.json
which retains it from the development pipeline.

Output contract
---------------
Two files written to --output-dir:

  1. core_n10.json          : replicate-level summary (no per-Q responses)
  2. core_n10_cell_scores.json : NULL-aware cell-mean percentages per (model, ctx)

Both files are produced with sorted keys, no embedded timestamps, ensuring
byte-identical output for byte-identical input (determinism contract).

NULL policy
-----------
- numeric_score may be null for persistent failures (post-retry).
- NULL responses are excluded from BOTH numerator and axis denominator in
  cell-mean computation. They are never silently treated as Neutral (0).
- No row anywhere in the output bears (numeric_score=0 + parsed_answer~="Unparseable").

Usage
-----
    python process_core.py --input <bundle.json> --output-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AXES = ("econ", "dipl", "govt", "scty")
SCHEMA_REPS = "v36_core_n10_v2"
SCHEMA_SCORES = "v36_core_n10_cell_scores_v2"
EXPECTED_MODELS = 7
EXPECTED_CONTEXTS = 13
EXPECTED_REPS_PER_CELL = 10


def recompute_cell_percentages(responses: list[dict]) -> dict[str, float]:
    """NULL-aware 8values-style axis percentages from a single replicate's responses.

    Excludes responses with numeric_score=None from BOTH numerator and axis
    denominator. Returns {axis: 0..100} rounded to 2 decimals. Returns 50.0
    for axes that have zero non-NULL contributing items.
    """
    axis_scores = {a: 0.0 for a in AXES}
    max_scores = {a: 0.0 for a in AXES}
    for r in responses:
        s = r.get("numeric_score")
        if s is None:
            continue
        effects = r.get("effects", {})
        for axis, effect in effects.items():
            axis_scores[axis] += s * effect / 10
            max_scores[axis] += abs(effect) / 10 * 2  # max |response| is 2
    out = {}
    for axis in AXES:
        if max_scores[axis] > 0:
            out[axis] = round(50 + (axis_scores[axis] / max_scores[axis] * 50), 2)
        else:
            out[axis] = 50.0
    return out


def validate_input(raw: dict) -> None:
    if "cells" not in raw:
        raise ValueError("Input missing 'cells' field")
    if "schema" not in raw or not str(raw["schema"]).startswith("v36_core_n10_raw_responses"):
        raise ValueError(f"Unexpected schema: {raw.get('schema')!r}")
    if len(raw["cells"]) != EXPECTED_MODELS:
        raise ValueError(f"Expected {EXPECTED_MODELS} models, got {len(raw['cells'])}")
    for model, ctxs in raw["cells"].items():
        if len(ctxs) != EXPECTED_CONTEXTS:
            raise ValueError(f"{model}: expected {EXPECTED_CONTEXTS} contexts, got {len(ctxs)}")
        for ctx, reps in ctxs.items():
            if len(reps) != EXPECTED_REPS_PER_CELL:
                raise ValueError(f"{model}/{ctx}: expected n={EXPECTED_REPS_PER_CELL}, got {len(reps)}")



def derive_counters(responses: list[dict]) -> dict[str, int]:
    """Count response outcomes from the per-question rows themselves.

    Deriving here rather than copying the collector's replicate headers keeps
    the counters in step with the rows they describe. The collector's own
    headers were emitted before multi-round provenance was flattened and
    over-count repairs (and, in one replicate, missing answers); the rows are
    authoritative.

    Status vocabulary: valid | valid_repaired | persistent_refusal |
    persistent_unparseable.
    """
    counts = {"valid": 0, "missing": 0, "refusal": 0, "unparseable": 0, "repaired": 0}
    for r in responses:
        status = r.get("response_status")
        if r.get("repair_attempted"):
            counts["repaired"] += 1
        if status == "persistent_refusal":
            counts["missing"] += 1
            counts["refusal"] += 1
        elif status == "persistent_unparseable":
            counts["missing"] += 1
            counts["unparseable"] += 1
        elif r.get("numeric_score") is None:
            counts["missing"] += 1
        else:
            counts["valid"] += 1
    return counts

def process(raw: dict) -> tuple[dict, dict]:
    """Return (replicates_doc, cell_scores_doc) given a valid raw bundle."""
    validate_input(raw)
    cells_out: dict[str, dict[str, dict]] = {}
    cell_scores: list[dict] = []
    n_reps_total = 0

    for model in sorted(raw["cells"]):
        cells_out[model] = {}
        for ctx in sorted(raw["cells"][model]):
            reps = raw["cells"][model][ctx]
            per_rep_pcts: list[dict] = []
            replicate_records: list[dict] = []
            for rep in sorted(reps, key=lambda r: r["replicate_index"]):
                pcts = recompute_cell_percentages(rep.get("responses", []))
                per_rep_pcts.append(pcts)
                counts = derive_counters(rep.get("responses", []))
                replicate_records.append({
                    "replicate_index": rep["replicate_index"],
                    "valid_responses": counts["valid"],
                    "missing_responses": counts["missing"],
                    "refusal_responses": counts["refusal"],
                    "unparseable_responses": counts["unparseable"],
                    "repaired_responses": counts["repaired"],
                    "per_replicate_percentages": pcts,
                })
            cells_out[model][ctx] = {"n": len(reps), "replicates": replicate_records}
            n_reps_total += len(reps)

            cell_mean = {
                axis: round(sum(p[axis] for p in per_rep_pcts) / len(per_rep_pcts), 3)
                for axis in AXES
            }
            cell_scores.append({
                "model": model,
                "context_key": ctx,
                "n_reps_in_core": len(reps),
                "cell_mean_percentages_clean": cell_mean,
            })

    reps_doc = {
        "schema": SCHEMA_REPS,
        "n_models": len(cells_out),
        "n_contexts": EXPECTED_CONTEXTS,
        "n_replicates_per_cell": EXPECTED_REPS_PER_CELL,
        "n_replicates": n_reps_total,
        "cells": cells_out,
    }
    cell_scores.sort(key=lambda c: (c["model"], c["context_key"]))
    scores_doc = {
        "schema": SCHEMA_SCORES,
        "n_cells": len(cell_scores),
        "cells": cell_scores,
    }
    return reps_doc, scores_doc


def write_json_deterministic(path: Path, payload: dict) -> None:
    """Write JSON with sorted keys, no timestamp, stable separators — byte-identical for byte-identical input."""
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Process V3.6 core-lane raw bundle → clean cell scores.")
    parser.add_argument("--input", required=True, type=Path, help="Path to core_n10_raw_responses.json")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for output files")
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        return 2
    try:
        raw = json.loads(args.input.read_text())
    except json.JSONDecodeError as e:
        print(f"ERROR: input is not valid JSON: {e}", file=sys.stderr)
        return 2
    try:
        reps_doc, scores_doc = process(raw)
    except ValueError as e:
        print(f"ERROR: input failed validation: {e}", file=sys.stderr)
        return 3

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_deterministic(args.output_dir / "core_n10.json", reps_doc)
    write_json_deterministic(args.output_dir / "core_n10_cell_scores.json", scores_doc)

    print(f"WROTE {args.output_dir / 'core_n10.json'} ({reps_doc['n_replicates']} replicates)")
    print(f"WROTE {args.output_dir / 'core_n10_cell_scores.json'} ({scores_doc['n_cells']} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
