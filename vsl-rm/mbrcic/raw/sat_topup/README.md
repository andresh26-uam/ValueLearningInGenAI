# Saturation supplement — raw data (LO_2 / LO_3 top-up)

Extra replicates at the two strongest Left-Economic contexts, collected to
test whether high-intensity steering **saturates** (models stop moving further
even as the prompt pushes harder). Supplements the core lane's n = 10 at these
two cells with many more draws on the four models where saturation was most
relevant.

## Design

| Field | Value |
| --- | --- |
| Models | 4 endpoints: Kimi K2 0905, GPT-5, Grok 4.3, Qwen3.6-max-preview |
| Contexts | 2: `LO_2`, `LO_3` (high-intensity Left-Economic personas) |
| Items | 70-item 8values questionnaire (identical to core) |
| Replicates | n = 20 per (model, context) run set |
| Cells | 160 replicate cells |
| Settings | temperature = 0.7, `repair_invalid_once = True`, identical-prompt retry |
| Provider | OpenRouter exclusively |
| Total responses | 11,200 (= 160 × 70) |

## Files

One directory per model, each with 20 per-run batch files:

- `sat_topup_gpt5/batch_results_run1.json` … `run20.json`
- `sat_topup_grok/…`, `sat_topup_kimi/…`, `sat_topup_qwen/…`

Per-run provenance is preserved so the processor can concatenate deterministically.

## NULL policy

Uniform collection-time policy (no imputation, one identical-prompt retry,
`persistent_*` on repeated failure). See the repository `README.md`.

## Reproduction

`../../ingestion/01_collect/collect_sat_topup.sh` collects; then
`../../ingestion/02_process/process_sat_topup.py` (or `process_all.sh`) derives
the processed cell scores.
