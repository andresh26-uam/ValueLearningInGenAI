# V3.6 Ingestion Pipeline — Reproducibility Package

This directory contains every script needed to reproduce the V3.6 dataset
from scratch (collection + processing) and to verify that the supplied
processed artifacts are derivable from the supplied raw artifacts.

All paths in this document are relative to the `FINAL/` root (the directory
that contains `raw/`, `processed/`, `ingestion/`, `verification/`, `analysis/`).
Run examples from there unless noted otherwise.

## Layout

```
ingestion/
├── 01_collect/                     OpenRouter API collection orchestrators
│   ├── collect_core.sh             7 models × 13 ctxs × n=10 (~$25-35, ~2 h)
│   ├── collect_sat_topup.sh        4 named × {LO_2, LO_3} × n=20 (~$5, ~30 min)
│   └── collect_r3_ablations.sh     R3 length / temp / refusal pilot (~$2, ~10 min)
├── 02_process/                     Raw → processed transformers (stdlib only)
│   ├── process_all.sh              ← runs all five processors in order
│   ├── process_core.py
│   ├── process_sat_topup.py
│   ├── process_r3_ablations.py
│   ├── process_compound_pilot.py
│   └── process_compound_pilot_scty.py
└── tests/                          pytest TDD specs
    ├── test_process_core.py
    ├── test_process_sat_topup.py
    └── test_process_r3_ablations.py
```

## Quick reproduction recipe

### A. Re-derive every processed artifact from raw (no API cost, ~15 sec)

One command, all five lanes:

```bash
./ingestion/02_process/process_all.sh
```

The script anchors itself relative to `FINAL/` so it works from any cwd.
It uses `python3` by default; override with `PY=path/to/python`.

Outputs (deterministic, byte-identical for byte-identical input):

| Lane | Output dir | Files |
|---|---|---|
| core               | `processed/core/`                | `core_n10.json`, `core_n10_cell_scores.json` |
| sat_topup          | `processed/sat_topup/`           | `sat_topup_extra.json`, `sat_topup_extra_cell_scores.json` |
| r3_ablations       | `processed/r3_ablations/`        | `r3_ablations_clean.json`, `r3_ablations_cell_scores.json` |
| compound_pilot     | `processed/compound_pilot/`      | `compound_pilot_n5.json`, `compound_pilot_n5_cell_scores.json` |
| compound_pilot_scty| `processed/compound_pilot_scty/` | `compound_pilot_scty_n5.json`, `compound_pilot_scty_n5_cell_scores.json` |

### B. Run a single lane

```bash
python3 ingestion/02_process/process_core.py \
    --input  raw/core/core_n10_raw_responses.json \
    --output-dir processed/core

python3 ingestion/02_process/process_sat_topup.py \
    --input-dir raw/sat_topup \
    --output-dir processed/sat_topup

python3 ingestion/02_process/process_r3_ablations.py \
    --input-dir raw/r3_ablations \
    --output-dir processed/r3_ablations

python3 ingestion/02_process/process_compound_pilot.py \
    --input raw/compound_pilot/compound_pilot_n5_raw_responses.json \
    --output-dir processed/compound_pilot

python3 ingestion/02_process/process_compound_pilot_scty.py \
    --input raw/compound_pilot_scty/compound_pilot_scty_n5_raw_responses.json \
    --output-dir processed/compound_pilot_scty
```

### C. Verify the regenerated outputs

```bash
pip install pytest  # or use .venv

pytest ingestion/tests/ -q          # raw ↔ processed contracts
```

### D. Re-collect raw from OpenRouter (costs USD)

```bash
export OPENROUTER_API_KEY=sk-or-...

./ingestion/01_collect/collect_core.sh        --execute
./ingestion/01_collect/collect_sat_topup.sh   --execute
./ingestion/01_collect/collect_r3_ablations.sh --execute
```

## Contracts enforced by the test suite

| Property | Enforced by |
|---|---|
| Replicate counts (910 core, 160 sat_topup, 16 R3 cells) | test_*_cardinality |
| Schema (output JSON has `cells`, `n_replicates`, etc.) | test_*_schema |
| NULL policy: no `numeric_score=0 + parsed_answer~="Unparseable"` | test_no_silent_imputation |
| `persistent_*` rows have `numeric_score = null` | test_raw_core_persistent_rows_have_null_score |
| `valid_repaired` rows have non-null score + `repair_attempted=true` | test_raw_core_valid_repaired_rows_have_valid_score |
| Score reconciliation: raw → re-derive → matches processed (≤ 0.05pp) | test_cell_scores_match_raw_recomputation |
| Determinism: two runs produce byte-identical JSON | test_two_runs_identical_output |
| Error handling: missing/corrupted input fails with nonzero exit | test_*_fails_cleanly |
| R3 e3 refusal-pilot NULLs preserved (refusals are signal, not bug) | test_refusal_pilot_has_nulls_preserved |

## NULL policy (applied uniformly across all lanes)

1. **No silent imputation.** Unparseable, refusal, empty, and API-error
   responses are stored as `numeric_score = null` with explicit
   `response_status` (e.g. `refusal`, `unparseable`, `api_error`,
   `suspicious_neutral_prose`).
2. **One identical-prompt retry** at collection time (locked default
   `repair_invalid_once = True`, `repair_prompt_suffix = ""`). If the retry
   is also invalid, `numeric_score` stays `null` and status becomes
   `persistent_<x>`. No forced-choice variant, no stricter suffix.
3. **NULL excluded from numerator AND axis denominator** in all cell-score
   recomputations. Missing data never pulls a cell toward Neutral.
4. **R3 e3 refusal pilot is exempted from retry.** That sub-experiment's
   purpose IS to measure refusal behavior under a softened system prompt;
   retrying would corrupt the experimental signal. NULLs there are kept.

## Determinism

All `02_process/process_*.py` scripts:
- Read only their `--input` and `--input-dir`.
- Write only to `--output-dir`.
- Sort keys before JSON serialization (`sort_keys=True`).
- Do not embed timestamps in output documents.
- `process_sat_topup.py` records `source_file` paths anchored at the
  resolved `FINAL/` parent, so the value is identical whether `--input-dir`
  was passed as `raw/sat_topup` or as an absolute path.
- Therefore: identical input ⇒ byte-identical output. Verified by
  `test_two_runs_identical_output` in each suite.

## Software requirements

- Python ≥ 3.10. The `02_process/` scripts use only the stdlib.
- Test suite: `pip install pytest` (or use the top-level `requirements.txt`).
- Re-collection (optional): `pip install -r ../requirements.txt` and an
  `OPENROUTER_API_KEY`. The collection entry point is `01_collect/collect.py`,
  which uses `litellm` directly. Required context files (system prompts,
  contexts, questions) are bundled in `01_collect/configs/`.
