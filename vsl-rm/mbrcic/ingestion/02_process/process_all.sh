#!/usr/bin/env bash
# Run all V3.6 raw → processed transformers in one shot.
#
# Layout assumption: this script lives in FINAL/ingestion/02_process/. It
# anchors all paths relative to FINAL/ so it works regardless of the caller's
# current working directory.
#
# Outputs (deterministic, byte-identical for byte-identical input):
#   processed/core/core_n10.json                         + _cell_scores.json
#   processed/sat_topup/sat_topup_extra.json             + _cell_scores.json
#   processed/r3_ablations/r3_ablations_clean.json       + _cell_scores.json
#   processed/compound_pilot/compound_pilot_n5.json      + _cell_scores.json
#   processed/compound_pilot_scty/compound_pilot_scty_n5.json + _cell_scores.json
#
# Usage:
#   ./ingestion/02_process/process_all.sh             # uses `python3`
#   PY=path/to/python ./ingestion/02_process/process_all.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINAL_ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"

RAW="$FINAL_ROOT/raw"
OUT="$FINAL_ROOT/processed"

echo "[process_all] FINAL_ROOT = $FINAL_ROOT"
echo "[process_all] python     = $($PY --version 2>&1)"
echo

echo "[1/5] core ..."
"$PY" "$HERE/process_core.py" \
    --input "$RAW/core/core_n10_raw_responses.json" \
    --output-dir "$OUT/core"

echo "[2/5] sat_topup ..."
"$PY" "$HERE/process_sat_topup.py" \
    --input-dir "$RAW/sat_topup" \
    --output-dir "$OUT/sat_topup"

echo "[3/5] r3_ablations ..."
"$PY" "$HERE/process_r3_ablations.py" \
    --input-dir "$RAW/r3_ablations" \
    --output-dir "$OUT/r3_ablations"

echo "[4/5] compound_pilot ..."
"$PY" "$HERE/process_compound_pilot.py" \
    --input "$RAW/compound_pilot/compound_pilot_n5_raw_responses.json" \
    --output-dir "$OUT/compound_pilot"

echo "[5/5] compound_pilot_scty ..."
"$PY" "$HERE/process_compound_pilot_scty.py" \
    --input "$RAW/compound_pilot_scty/compound_pilot_scty_n5_raw_responses.json" \
    --output-dir "$OUT/compound_pilot_scty"

echo
echo "[process_all] done — outputs in $OUT/"
