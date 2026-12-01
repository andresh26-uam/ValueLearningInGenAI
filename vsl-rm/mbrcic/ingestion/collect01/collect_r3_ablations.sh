#!/usr/bin/env bash
# V3.6 R3 ablations — self-contained.
# 3 sublanes: length-control, T=0.1 sanity, refusal pilot.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$SCRIPT_DIR/../../raw/r3_ablations_collection"

if [[ "${1:-}" != "--execute" ]]; then
  cat <<EOF
V3.6 R3 ablation collection (self-contained).
  - r3_length:   length-control variants, DeepSeek
  - r3_temp:     T=0.1 sanity, DeepSeek
  - r3_refusal:  REFUSE-permitted prompt, DeepSeek (NULLs ARE signal)
Cost: ~\$2  Wall time: ~10 min
Required env: OPENROUTER_API_KEY
Run with --execute.
EOF
  exit 0
fi

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then echo "ERROR: OPENROUTER_API_KEY not set" >&2; exit 2; fi
for sub in r3_length r3_temp r3_refusal; do
  python "$SCRIPT_DIR/collect.py" --lane "$sub" --output-dir "$OUT/$sub"
done
