#!/usr/bin/env bash
# V3.6 core collection — self-contained.
# 7 models × 13 contexts × n=10 = 910 replicates. ~$25-35 OpenRouter.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$SCRIPT_DIR/../../raw/core_collection"

if [[ "${1:-}" != "--execute" ]]; then
  cat <<EOF
V3.6 core collection (self-contained).
  - 7 models × 13 contexts × n=10
  - Locked policy: repair_invalid_once=True, identical prompt
  - Output: $OUT
Cost: ~\$25-35  Wall time: ~2h
Required env: OPENROUTER_API_KEY
Run with --execute.
EOF
  exit 0
fi

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then echo "ERROR: OPENROUTER_API_KEY not set" >&2; exit 2; fi
exec python "$SCRIPT_DIR/collect.py" --lane core --output-dir "$OUT"
