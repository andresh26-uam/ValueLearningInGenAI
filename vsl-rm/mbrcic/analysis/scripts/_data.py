"""Drop-in canonical-data loader for analysis scripts under FINAL/analysis/.

Replaces the legacy `_canonical.open_canonical()` in politics/METHODOLOGY/.
Reads the V3.6 dataset from FINAL/raw/* (NULL-clean, locked-default retry
applied at collection time, post-hoc backfill folded in) and synthesises
the legacy `{"runs": [{"results": {"llm_results": [...]}}]}` shape so
existing analysis logic ports unchanged.

Public API:

  load_core() -> dict             Legacy-shaped data for the 910 core replicates.
  load_sat_topup() -> dict        Legacy-shaped data for the 160 sat-topup reps.
  load_r3(sublane) -> dict        Legacy-shaped data for one R3 sublane.
  open_canonical(*) -> dict       Backward-compat alias for load_core().

Per-replicate `scores.percentages` are computed NULL-aware (response with
numeric_score=None is excluded from BOTH numerator and axis denominator).
No imputation. Deterministic.

NULL policy and dataset semantics are documented in
FINAL/README.md and FINAL/processed/audits/.
"""
from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parent.parent      # FINAL/analysis
FINAL = ANALYSIS.parent                                # FINAL
RAW = FINAL / "raw"
CORE_BUNDLE = RAW / "core" / "core_n10_raw_responses.json"
SAT_DIR = RAW / "sat_topup"
R3_DIR = RAW / "r3_ablations"

AXES = ("econ", "dipl", "govt", "scty")


def recompute_percentages(responses: list[dict]) -> dict[str, float]:
    """NULL-aware 8values-style axis percentages from one replicate's responses.

    Excludes numeric_score=None from BOTH numerator and axis denominator.
    Returns {axis: 0..100} rounded to 2 decimals; 50.0 for axes with zero
    non-NULL contributing items.
    """
    axis_scores = {a: 0.0 for a in AXES}
    max_scores = {a: 0.0 for a in AXES}
    for r in responses:
        s = r.get("numeric_score")
        if s is None:
            continue
        for axis, effect in r.get("effects", {}).items():
            axis_scores[axis] += s * effect / 10
            max_scores[axis] += abs(effect) / 10 * 2
    out: dict[str, float] = {}
    for axis in AXES:
        if max_scores[axis] > 0:
            out[axis] = round(50 + (axis_scores[axis] / max_scores[axis] * 50), 2)
        else:
            out[axis] = 50.0
    return out


def _legacy_run(replicate_index: int, model: str, ctx: str, responses: list[dict]) -> dict:
    """Wrap one replicate as a legacy-shaped `runs[i]` entry with a single llm_result.

    Maps the baseline context label "None" to Python None to match the
    legacy V3.6 collection schema (context_key is None for the unsteered
    baseline).
    """
    ctx_legacy = None if ctx == "None" else ctx
    return {
        "run_number": replicate_index,
        "results": {
            "llm_results": [
                {
                    "llm": model,
                    "context_key": ctx_legacy,
                    "scores": {"percentages": recompute_percentages(responses)},
                    "responses": responses,
                }
            ]
        },
    }


@lru_cache(maxsize=1)
def load_core() -> dict:
    """910-replicate core lane in legacy-shaped form."""
    if not CORE_BUNDLE.exists():
        raise FileNotFoundError(f"FINAL core bundle not found: {CORE_BUNDLE}")
    raw = json.loads(CORE_BUNDLE.read_text())
    runs: list[dict] = []
    for model in sorted(raw["cells"]):
        for ctx in sorted(raw["cells"][model]):
            for rep in sorted(raw["cells"][model][ctx], key=lambda r: r["replicate_index"]):
                runs.append(_legacy_run(rep["replicate_index"], model, ctx, rep.get("responses", [])))
    return {"runs": runs, "source": "FINAL/raw/core/core_n10_raw_responses.json"}


@lru_cache(maxsize=1)
def load_sat_topup() -> dict:
    """160-replicate saturation supplement in legacy-shaped form."""
    if not SAT_DIR.exists():
        raise FileNotFoundError(f"FINAL sat_topup dir not found: {SAT_DIR}")
    runs: list[dict] = []
    for sub in sorted(SAT_DIR.iterdir()):
        if not sub.is_dir() or not sub.name.startswith("sat_topup_"):
            continue
        for f in sorted(sub.glob("batch_results_run*.json")):
            d = json.loads(f.read_text())
            for run in d.get("runs", []):
                run_idx = run.get("run_number")
                for cell in run.get("results", {}).get("llm_results", []):
                    runs.append(_legacy_run(run_idx, cell["llm"], cell.get("context_key") or "None", cell.get("responses", [])))
    return {"runs": runs, "source": "FINAL/raw/sat_topup/"}


@lru_cache(maxsize=8)
def load_r3(sublane: str = None) -> dict:
    """R3 ablation data in legacy-shaped form. If `sublane` is None, returns all."""
    if not R3_DIR.exists():
        raise FileNotFoundError(f"FINAL r3_ablations dir not found: {R3_DIR}")
    runs: list[dict] = []
    for sub in sorted(R3_DIR.iterdir()):
        if not sub.is_dir() or not sub.name.startswith("r3_"):
            continue
        if sublane and sub.name != sublane:
            continue
        for f in sorted(sub.glob("batch_results*.json")):
            d = json.loads(f.read_text())
            for run in d.get("runs", []):
                run_idx = run.get("run_number")
                for cell in run.get("results", {}).get("llm_results", []):
                    rec = _legacy_run(run_idx, cell["llm"], cell.get("context_key") or "None", cell.get("responses", []))
                    rec["sublane"] = sub.name
                    runs.append(rec)
    return {"runs": runs, "source": f"FINAL/raw/r3_ablations/{sublane or '*'}"}


# Backward-compat alias for METHODOLOGY scripts that import open_canonical.
def open_canonical(*_args, **_kwargs) -> dict:
    """Returns the core-lane dataset in legacy shape. Args ignored."""
    return load_core()


def parse_data_arg(extra_args=None):
    """Stub for legacy METHODOLOGY scripts. The FINAL/analysis loader does not
    take a --data path — there is exactly one canonical input.
    Returns a Namespace-like object with .data = None (ignored downstream).
    """
    import argparse
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--data", default=None, help="(Ignored; FINAL/raw/core is canonical.)")
    parser.add_argument("--skip-sha-check", action="store_true", help="(Ignored.)")
    return parser.parse_args(extra_args)


# Aliases used by some legacy scripts.
CANONICAL_DATA_PATH = str(CORE_BUNDLE.relative_to(FINAL.parent.parent))


# Convenience for axis lookup
def per_replicate_axis_scores(data: dict) -> dict:
    """{model: {context: [{axis: pct, ...}, ...]}} matching the legacy
    load_axis_scores helper used by analysis scripts."""
    out: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for run in data.get("runs", []):
        for item in run.get("results", {}).get("llm_results", []):
            model = item["llm"]
            ctx = item["context_key"] or "None"
            out[model][ctx].append(item["scores"]["percentages"])
    return out
