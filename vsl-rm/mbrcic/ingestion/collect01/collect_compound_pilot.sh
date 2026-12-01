#!/usr/bin/env bash
# Compound-quadrant pilot (econ x government) — reproduction helper.
#
# 7 models * 4 compound contexts (LA_3, LL_3, RA_3, RL_3) + auto-added None
# baseline * n=5 replicates * 70 8values questions = 175 replicates /
# 12,250 question-level responses on the econ-government plane.
#
# Settings (matching the main study):
#   temperature           = 0.7
#   repair_invalid_once   = True
#   repair_prompt_suffix  = ""     (identical-prompt single retry)
#   provider              = openrouter exclusively
#   max_concurrent        = 30     (Qwen-tolerant)

set -euo pipefail

cat <<'INSTRUCTIONS'
=== Compound-pilot (econ x government) reproduction ===

Step 1 — raw data:

  The canonical raw bundle is shipped with this package:

    raw/compound_pilot/compound_pilot_n5_raw_responses.json

  Re-collection from the OpenRouter API is not wired through this
  package's collect.py entry point. The original collection used an
  external batch driver; if you need to re-collect, restore that
  tooling and then re-bundle with:

    python ingestion/01_collect/bundle_compound_pilot_raw.py

Step 2 — process raw → analysis-ready files:

  python ingestion/02_process/process_compound_pilot.py

  Outputs:
    processed/compound_pilot/compound_pilot_n5.json
    processed/compound_pilot/compound_pilot_n5_cell_scores.json

  (Or run ./ingestion/02_process/process_all.sh to do every lane.)

Step 3 — verify coherence + NULL policy:

  pytest ingestion/tests/ -q

Step 4 — analyze + visualize:

  python analysis/scripts/analyze_compound_pilot.py    # tab:compound-coverage-govt
  python analysis/scripts/viz_appendix_grids.py        # compound_pilot_compass_grid.png
INSTRUCTIONS
