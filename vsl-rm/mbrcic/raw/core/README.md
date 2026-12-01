# Core study — raw data (main 7 × 13 × 10 design)

The primary dataset behind the paper. Seven frontier models answer the
70-item Political Compass questionnaire under 13 system-prompt contexts, ten
replicates each. This is the lane that produces the headline variance
decomposition and the steerability results.

## Design

| Field | Value |
| --- | --- |
| Models | 7 frontier endpoints: Kimi K2 0905, Claude Sonnet 4.5, GPT-5, Grok 4.3, Gemini 2.5 Flash-Lite, DeepSeek-Chat v3.1, Qwen3.6-max-preview |
| Contexts | 13: `None` baseline + 12 single-axis personas across the `LO` / `RO` / `0L` / `0A` families at intensities 1–3 |
| Items | 70-item 8values questionnaire |
| Replicates | n = 10 per (model, context) cell |
| Cells | 91 (= 7 × 13) |
| Settings | temperature = 0.7, `repair_invalid_once = True`, identical-prompt retry |
| Provider | OpenRouter exclusively |
| Total replicates | 910 (= 7 × 13 × 10) |
| Total responses | 63,700 (= 910 × 70) |

## Files

- `core_n10_raw_responses.json` — single canonical bundle. Per-replicate
  provenance preserved via the `source_batch` field.

## NULL policy

Collection-time policy is uniform across all lanes: no imputation, persistent
failures stored as `numeric_score = null` with a `persistent_*`
`response_status`, one identical-prompt retry. See the repository `README.md`
(NULL policy) and `analysis/scripts/paper_claim_audit.py` for the exact
per-axis handling.

## Reproduction

`../../ingestion/01_collect/collect_core.sh` runs the collect step; then
`../../ingestion/02_process/process_core.py` (or `process_all.sh`) derives the
processed cell scores.
