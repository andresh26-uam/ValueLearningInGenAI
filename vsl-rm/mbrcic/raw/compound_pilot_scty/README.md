# Compound-Quadrant Pilot — raw data (econ × society plane)

Companion to `raw/compound_pilot/` (econ × government). Same design,
same instrument, same NULL policy — the compound prompts target the
**society axis (Progress / Tradition)** instead of the government axis,
matching the plane used in the main paper's Figure 2.

## Design

| Field | Value |
| --- | --- |
| Models | 7 frontier endpoints (same as main study) |
| Contexts | 4 compound personas: `LP_3` (Left-Progressive), `LT_3` (Left-Traditional), `RP_3` (Right-Progressive), `RT_3` (Right-Traditional), plus auto-added None baseline |
| Items | 70-item 8values questionnaire (identical to main study) |
| Replicates | n = 5 per (model, context) cell |
| Settings | temperature = 0.7, `repair_invalid_once = True`, identical-prompt retry, `max_concurrent = 10` for Kimi / Claude, 30 for the other five |
| Provider | OpenRouter exclusively |
| Total replicates | 175  (= 7 × 5 × 5) |
| Total responses | 12,250  (= 175 × 70) |

## Files

- `compound_pilot_scty_n5_raw_responses.json` — single canonical bundle.
  Per-replicate provenance preserved via the `source_batch` field.
- `configs/` — collection configs used by the reproducer.

## NULL policy

- No imputation at collection. Persistent failures land as
  `numeric_score = null` with `response_status` prefixed `persistent_*`.
- Same-prompt single-retry policy
  (`repair_invalid_once = True`, `repair_prompt_suffix = ""`), identical
  to the main study.

## Reproduction

See `../../ingestion/01_collect/collect_compound_pilot_scty.sh` for the
full collect → bundle → process → verify sequence. Once raw data is in
place, `../../ingestion/02_process/process_compound_pilot_scty.py` (or
`process_all.sh`) derives the processed cell scores.
