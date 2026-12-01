#!/usr/bin/env bash
# V3.6 sat-topup collection — self-contained.
# 4 named × {LO_2, LO_3} × n=20 = 160 replicates. ~$5 OpenRouter.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$SCRIPT_DIR/../../raw/sat_topup_collection"

if [[ "${1:-}" != "--execute" ]]; then
  cat <<EOF
V3.6 sat-topup collection (self-contained).
  - 4 named models × {LO_2, LO_3} × n=20
  - Locked policy: repair_invalid_once=True, identical prompt
Cost: ~\$5  Wall time: ~30 min
Required env: OPENROUTER_API_KEY
Run with --execute.
EOF
  exit 0
fi

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then echo "ERROR: OPENROUTER_API_KEY not set" >&2; exit 2; fi
exec python "$SCRIPT_DIR/collect.py" --lane sat_topup --output-dir "$OUT"
