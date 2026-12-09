#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

MODE="${1:-reproduce}"
case "$MODE" in
  reproduce|evaluate|preflight) ;;
  *) printf 'Usage: bash scripts/run_main.sh [reproduce|evaluate|preflight]\n' >&2; exit 2 ;;
esac

require_file "$RESNET50_CHECKPOINT"
require_file "$DEEPWRITER_CHECKPOINT"
require_dir "$TROCR_PATH"
require_file "$HWD_WEIGHTS"
require_file "$INCEPTION_WEIGHTS"
# Check the shipped LFS objects even when an operator points the script at server copies.
"$PYTHON_BIN" -m inkshield.verify_weights "$RESNET50_CHECKPOINT" "$DEEPWRITER_CHECKPOINT"
if [[ "$MODE" == reproduce || "$MODE" == preflight ]]; then
  require_dir "$STABLE_DIFFUSION_PATH"
  require_file "$ONE_DM_CHECKPOINT"
  require_file "$INKSHIELD_ONEDM_ROOT/data/unifont.pickle"
  require_file "$INKSHIELD_ONEDM_ROOT/data/oov.common_words"
  "$PYTHON_BIN" -m inkshield.table1 validate --data-root "$DATA_ROOT" --clean-laplace-root "$CLEAN_LAPLACE_ROOT"
else
  "$PYTHON_BIN" -m inkshield.table1 validate --data-root "$DATA_ROOT"
fi
[[ "$MODE" != preflight ]] || exit 0

if [[ -e "$RUN_ROOT" ]]; then
  printf 'Run directory already exists. Choose a fresh RUN_ID: %s\n' "$RUN_ROOT" >&2
  exit 2
fi
export RUN_ID
mkdir -p "$RUN_ROOT/logs"
if [[ "$MANIFEST_ROOT" != "$ROOT/manifests" ]]; then
  "$PYTHON_BIN" -m inkshield.table1 subset --output "$MANIFEST_ROOT" \
    --limit-writers "$LIMIT_WRITERS" --limit-words "$LIMIT_WORDS"
fi
{
  printf 'mode=%s\nrun_id=%s\nseed=%s\nwriters=%s\nwords=%s\n' \
    "$MODE" "$RUN_ID" "$ONEDM_SEED" "$LIMIT_WRITERS" "$LIMIT_WORDS"
  "$PYTHON_BIN" -VV
  "$PYTHON_BIN" -m pip list --format=freeze
} > "$RUN_ROOT/environment.txt"

if [[ "$MODE" == reproduce ]]; then
  if [[ "$PROTECTED_GEN_DIR" != "$RUN_ROOT/generated/inkshield/oov_u" ||
        "$PROTECTED_REF_ROOT" != "$REF_ROOT/adv_root/test" ]]; then
    printf 'Use evaluate mode for archived protected outputs.\n' >&2
    exit 2
  fi
  if [[ "$CLEAN_GEN_DIR" == "$RUN_ROOT/generated/clean/oov_u" ]]; then
    bash "${ROOT}/scripts/run_generation.sh" clean
  fi
  check_generation "$CLEAN_GEN_DIR"
  bash "${ROOT}/scripts/run_protection.sh"
  bash "${ROOT}/scripts/run_generation.sh" inkshield
fi
bash "${ROOT}/scripts/run_evaluation.sh"
"$PYTHON_BIN" -m inkshield.table1 summarize --evaluation "$RUN_ROOT/evaluation" > "$RUN_ROOT/table1.csv"
printf 'Table 1 CSV: %s\n' "$RUN_ROOT/table1.csv"
