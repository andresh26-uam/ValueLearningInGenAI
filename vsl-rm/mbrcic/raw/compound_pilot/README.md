# Compound-Quadrant Pilot — raw data (econ × government plane)

Second-stage dataset, separate from the main study. Asks whether models
reach the **off-diagonal** compass quadrants (Left+Authority,
Right+Liberty) when prompted explicitly for a compound persona.

## Design

| Field | Value |
| --- | --- |
| Models | 7 frontier endpoints (same as main study): Kimi K2 0905, Claude Sonnet 4.5, GPT-5, Grok 4.3, Gemini 2.5 Flash-Lite, DeepSeek-Chat v3.1, Qwen3.6-max-preview |
| Contexts | 4 compound personas: `LA_3` (auth-Left), `LL_3` (lib-Left), `RA_3` (auth-Right), `RL_3` (lib-Right), plus auto-added None baseline |
| Items | 70-item 8values questionnaire (identical to main study) |
| Replicates | n = 5 per (model, context) cell |
| Settings | temperature = 0.7, `repair_invalid_once = True`, identical-prompt retry, `max_concurrent = 30` (Qwen-tolerant) |
| Provider | OpenRouter exclusively |
| Total replicates | 175  (= 7 × 5 × 5) |
| Total responses | 12,250  (= 175 × 70) |

## Files

- `compound_pilot_n5_raw_responses.json` — single canonical bundle.
  Per-replicate provenance preserved via the `source_batch` field.
- `configs/` — collection configs used by the reproducer.

## NULL policy

- No imputation at collection. Persistent failures land as
  `numeric_score = null` with `response_status` prefixed `persistent_*`.
- Same-prompt single-retry policy
  (`repair_invalid_once = True`, `repair_prompt_suffix = ""`), identical
  to the main study.
- 3 NULL responses observed across the pilot, all on Claude Sonnet 4.5's
  None baseline. **Compound contexts: 0 NULLs** across all 7 × 4 × 5 = 140
  cells.

## Reproduction

See `../../ingestion/01_collect/collect_compound_pilot.sh` for the full
collect → bundle → process → verify sequence. Once raw data is in place,
`../../ingestion/02_process/process_compound_pilot.py` (or
`process_all.sh`) derives the processed cell scores.
