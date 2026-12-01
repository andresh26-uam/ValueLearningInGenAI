# R3 ablations — raw data (robustness checks, DeepSeek-Chat v3.1)

Three targeted ablations that probe whether the steerability signal is an
artifact of prompt length, sampling temperature, or forced answering. All run
on a single model (DeepSeek-Chat v3.1) as controlled robustness checks, not as
part of the main cross-model design.

## Sublanes

| Sublane | Directory | What it tests |
| --- | --- | --- |
| E1 — length control | `r3_e1_length/` | A neutral-but-long persona (`NEUT_LENGTH`) vs. partisan personas, to separate prompt *length* from prompt *content* |
| E2 — temperature sanity | `r3_e2_temp/` | The same contexts re-run at temperature = 0.1, to check the effect survives low-temperature decoding |
| E3 — refusal pilot | `r3_e3_refusal/` | A prompt that explicitly permits refusal, to measure the refusal floor. **NULLs here are the signal**, so this sublane is exempt from retry |

## Design

| Field | Value |
| --- | --- |
| Model | DeepSeek-Chat v3.1 |
| Items | 70-item 8values questionnaire |
| Cells | 16 across the three sublanes |
| Provider | OpenRouter exclusively |

## Files

- `r3_e1_length/batch_results.json`
- `r3_e2_temp/batch_results.json`
- `r3_e3_refusal/batch_results.json`

## NULL policy

E1 and E2 follow the uniform policy (no imputation, one identical-prompt
retry). **E3 is exempt from retry**: a refusal is the experimental outcome, so
persistent NULLs are kept as-is and analyzed as the refusal rate.

## Reproduction

`../../ingestion/01_collect/collect_r3_ablations.sh` collects all three
sublanes; then `../../ingestion/02_process/process_r3_ablations.py` (or
`process_all.sh`) derives the processed cell scores.
