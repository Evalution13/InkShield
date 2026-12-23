#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

check_generation "$CLEAN_GEN_DIR" --decode
check_generation "$PROTECTED_GEN_DIR" --decode
require_dir "$PROTECTED_REF_ROOT"
EVAL="$RUN_ROOT/evaluation"
mkdir -p "$EVAL" "$RUN_ROOT/logs"

target_metrics=()
if [[ -f "$PROTECTED_METRICS_CSV" ]]; then
  target_metrics=(--target_metrics_csv "$PROTECTED_METRICS_CSV")
fi
for evaluator in supervised_cnn deepwriter; do
  if [[ "$evaluator" == deepwriter ]]; then
    checkpoint=(--deepwriter_ckpt "$DEEPWRITER_CHECKPOINT")
  else
    checkpoint=(--supervised_cnn_ckpt "$RESNET50_CHECKPOINT")
  fi
  "$PYTHON_BIN" -m inkshield.evaluation.cli mimicry --evaluator "$evaluator" \
    --gallery_root "$DATA_ROOT/test" --gallery_manifest "$GALLERY_MANIFEST" \
    --clean_gen_dir "$CLEAN_GEN_DIR" --protected_gen_dir "$PROTECTED_GEN_DIR" \
    --target_pool_csv "$TARGET_POOL_CSV" --target_slot far_p95 "${target_metrics[@]}" \
    --output_dir "$EVAL/mimicry/$evaluator" --strict --device "$DEVICE" "${checkpoint[@]}" \
    2>&1 | tee "$RUN_ROOT/logs/mimicry_$evaluator.log"
done

"$PYTHON_BIN" -m inkshield.evaluation.cli stealth --clean_root "$DATA_ROOT/test" \
  --protected_root "$PROTECTED_REF_ROOT" --manifest "$REFERENCE_MANIFEST" \
  --method_name inkshield --output_dir "$EVAL/stealth/inkshield" \
  --mask_mode edge --mask_threshold 0.92 --edge_threshold 0.12 --edge_width 1 \
  --lpips --strict --device "$DEVICE" 2>&1 | tee "$RUN_ROOT/logs/stealth.log"

for method in clean inkshield; do
  gen_dir="$CLEAN_GEN_DIR"
  if [[ "$method" == inkshield ]]; then gen_dir="$PROTECTED_GEN_DIR"; fi
  "$PYTHON_BIN" -m inkshield.evaluation.cli content --gen_dir "$gen_dir" --method_name "$method" \
    --output_dir "$EVAL/content/$method" --ocr_backend trocr --trocr_path "$TROCR_PATH" \
    --local_files_only --strict --device "$DEVICE" 2>&1 | tee "$RUN_ROOT/logs/content_$method.log"
  "$PYTHON_BIN" -m inkshield.evaluation.cli quality --gen_dir "$gen_dir" --real_dir "$DATA_ROOT/test" \
    --method_name "$method" --output_dir "$EVAL/quality/$method" --strict --device "$DEVICE" \
    --batch_size "$QUALITY_BATCH_SIZE" --hwd_weights "$HWD_WEIGHTS" --inception_weights "$INCEPTION_WEIGHTS" \
    2>&1 | tee "$RUN_ROOT/logs/quality_$method.log"
done

table1_csv="$("$PYTHON_BIN" -m inkshield.table1 summarize --evaluation "$EVAL" --strict-coverage \
  --limit-writers "$LIMIT_WRITERS" --limit-words "$LIMIT_WORDS")"
printf '%s\n' "$table1_csv" > "$RUN_ROOT/table1.csv"
