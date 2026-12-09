#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

# Regenerate a candidate pool in an output directory for protocol inspection.
# Historical scores use the released, verified mapping under manifests/.
OUTPUT_CSV="${OUTPUT_CSV:-$RUN_ROOT/derived/target_pool_far_p95.csv}"
if [[ -e "$OUTPUT_CSV" ]]; then
  printf 'Choose a fresh OUTPUT_CSV: %s\n' "$OUTPUT_CSV" >&2
  exit 2
fi
"$PYTHON_BIN" -m inkshield.protection.build_target_pool \
  --style_root "$DATA_ROOT" --split test --one_dm "$ONE_DM_CHECKPOINT" \
  --cfg "$ROOT/configs/onedm_iam64.yaml" --output_csv "$OUTPUT_CSV" \
  --target_slots 'far_p95:0.95' --low_weight 2.0 --high_weight 1.0 --device "$DEVICE"
