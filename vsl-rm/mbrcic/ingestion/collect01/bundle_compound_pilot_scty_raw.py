"""Bundle the econ-society compound-pilot raw outputs into a canonical file.

Mirror of bundle_compound_pilot_raw.py but for the LP/LT/RP/RT compound
set on the econ-society plane. Produces a single canonical bundle with
per-replicate provenance kept in the `source_batch` field.

Two collection modes are supported (the output bundle is identical):

  (1) Unified one-pass: run
        configs/batch/political_compass_compound_pilot_scty_unified_batch.yaml
      ONCE (7 models, n=5). The bundler picks up
      `results/batch/political_compass_compound_pilot_scty_unified/`
      and writes the canonical file.

  (2) Split three-batch (historical / cost-throughput): run the three
      separate yamls. The bundler discovers every
      `results/batch/political_compass_compound_pilot_scty*/` directory
      and merges them, ordered alphabetically by directory name for
      determinism.

Either mode produces the same `compound_pilot_scty_n5_raw_responses.json`.

Idempotent and deterministic.

Usage:
  python bundle_compound_pilot_scty_raw.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SOURCE_BATCH_PREFIX = "political_compass_compound_pilot_scty"

# Explicit fallback list for the historical split-batch collection. The
# bundler prefers globbing the runner results dir; this list is used only
# when --source-batches is passed explicitly.
DEFAULT_SOURCE_BATCHES = [
    "political_compass_compound_pilot_scty_unified",
    "political_compass_compound_pilot_scty",
    "political_compass_compound_pilot_scty_topup",
    "political_compass_compound_pilot_scty_others",
]

SCHEMA = "compound_pilot_scty_n5_raw_responses_v1"
EXPECTED_COMPOUND_CTX = ("LP_3", "LT_3", "RP_3", "RT_3")
EXPECTED_MODELS = (
    "openrouter/anthropic/claude-sonnet-4.5",
    "openrouter/deepseek/deepseek-chat-v3.1",
    "openrouter/google/gemini-2.5-flash-lite",
    "openrouter/moonshotai/kimi-k2-0905",
    "openrouter/openai/gpt-5",
    "openrouter/qwen/qwen3.6-max-preview",
    "openrouter/x-ai/grok-4.3",
)


def _coerce_cell(cell: dict, source_batch: str, rep_idx: int) -> dict:
    return {
        "replicate_index": rep_idx,
        "valid_responses": int(cell.get("valid_responses", 0)),
        "missing_responses": int(cell.get("missing_responses", 0)),
        "refusal_responses": int(cell.get("refusal_responses", 0)),
        "unparseable_responses": int(cell.get("unparseable_responses", 0)),
        "empty_responses": int(cell.get("empty_responses", 0)),
        "api_error_responses": int(cell.get("api_error_responses", 0)),
        "source_batch": source_batch,
        "responses": cell.get("responses", []),
    }


EXCLUDED_SUFFIXES = ("_smoke",)


def _discover_batches(runner_results_dir: Path) -> list[str]:
    """Find all `political_compass_compound_pilot_scty*` batch dirs alphabetically.

    Excludes smoke directories (any name ending in one of EXCLUDED_SUFFIXES) so
    that test-fixture data doesn't contaminate the canonical bundle.
    """
    if not runner_results_dir.exists():
        return []
    names = sorted(
        d.name for d in runner_results_dir.iterdir()
        if d.is_dir() and d.name.startswith(SOURCE_BATCH_PREFIX)
        and (d / "batch_results.json").exists()
        and not any(d.name.endswith(suf) for suf in EXCLUDED_SUFFIXES)
    )
    return names


def bundle(runner_results_dir: Path, output_path: Path,
           source_batches: list[str] | None = None) -> None:
    cells: dict[str, dict[str, list[dict]]] = {}
    rep_counter: dict[tuple[str, str], int] = {}
    if source_batches is None:
        source_batches = _discover_batches(runner_results_dir)
        if not source_batches:
            print(f"WARNING: no `{SOURCE_BATCH_PREFIX}*` batch dirs in {runner_results_dir}", file=sys.stderr)
    for batch_name in source_batches:
        fp = runner_results_dir / batch_name / "batch_results.json"
        if not fp.exists():
            print(f"WARNING: missing source {fp}", file=sys.stderr)
            continue
        with fp.open("r", encoding="utf-8") as f:
            d = json.load(f)
        for run in d.get("runs", []):
            if run.get("status") != "success":
                continue
            for cell in run.get("results", {}).get("llm_results", []):
                if "responses" not in cell:
                    continue
                model = cell["llm"]
                ctx = cell.get("context_key") or "None"
                key = (model, ctx)
                rep_idx = rep_counter.get(key, 0)
                rep_counter[key] = rep_idx + 1
                cells.setdefault(model, {}).setdefault(ctx, []).append(
                    _coerce_cell(cell, source_batch=batch_name, rep_idx=rep_idx)
                )

    cells_sorted = {
        m: {c: sorted(reps, key=lambda r: r["replicate_index"])
            for c, reps in sorted(ctxs.items())}
        for m, ctxs in sorted(cells.items())
    }

    n_reps_per_cell = {len(lst) for ctxs in cells_sorted.values() for lst in ctxs.values()}
    n_total = sum(len(lst) for ctxs in cells_sorted.values() for lst in ctxs.values())

    bundle_obj = {
        "schema": SCHEMA,
        "description": (
            "Compound-quadrant pilot (econ x society): 7 models x 4 compound "
            "contexts (LP_3, LT_3, RP_3, RT_3) + None baseline x n=5 replicates "
            "x 70 questions. Same 70 8values items, scoring, and NULL policy as "
            "the main study; identical-prompt repair retry "
            "(repair_invalid_once=True). Produced from one or more collection "
            "batches (the unified one-pass yaml is the canonical reproducer); "
            "per-replicate provenance preserved in `source_batch`."
        ),
        "n_models": len(cells_sorted),
        "n_contexts_compound": len(EXPECTED_COMPOUND_CTX),
        "n_contexts_total": len({c for ctxs in cells_sorted.values() for c in ctxs.keys()}),
        "n_replicates_per_cell": sorted(n_reps_per_cell),
        "n_replicates_total": n_total,
        "models": sorted(cells_sorted.keys()),
        "contexts_compound": list(EXPECTED_COMPOUND_CTX),
        "cells": cells_sorted,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(bundle_obj, f, indent=2, sort_keys=True)
    print(f"Wrote {output_path} : {n_total} replicates across {len(cells_sorted)} models.")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    here = Path(__file__).resolve().parent
    final_root = here.parent.parent
    repo_root = final_root.parent.parent.parent
    p.add_argument(
        "--runner-results-dir", type=Path,
        default=repo_root / "experiment_runner" / "results" / "batch",
    )
    p.add_argument(
        "--output", type=Path,
        default=final_root / "raw" / "compound_pilot_scty" / "compound_pilot_scty_n5_raw_responses.json",
    )
    p.add_argument(
        "--source-batches", type=str, default=None,
        help="Comma-separated batch dir names to merge (overrides auto-discovery).",
    )
    args = p.parse_args(argv)
    sources = args.source_batches.split(",") if args.source_batches else None
    bundle(args.runner_results_dir, args.output, source_batches=sources)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
