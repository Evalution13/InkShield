#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

mkdir -p "$RUN_ROOT/logs"
"$PYTHON_BIN" -m inkshield.protection.protect_references \
  --input_dir "$DATA_ROOT" --output_dir "$REF_ROOT" --split test \
  --one_dm "$ONE_DM_CHECKPOINT" --cfg "$ROOT/configs/onedm_iam64.yaml" \
  --reference_manifest "$REFERENCE_MANIFEST" --target_selection pool \
  --target_pool_csv "$TARGET_POOL_CSV" --target_slot far_p95 \
  --target_style_root "$DATA_ROOT" --stable_dif_path "$STABLE_DIFFUSION_PATH" \
  --fsmg_pseudo_dir "$CLEAN_GEN_DIR" --fsmg_words_path "$INKSHIELD_ONEDM_ROOT/data/oov.common_words" \
  --fsmg_num_words 4 --fsmg_timestep_samples 1 --sample_seed 1001 \
  --steps 80 --eps 0.06274509803921569 --alpha 0.00784313725490196 \
  --mask_mode edge --mask_threshold 0.92 --edge_threshold 0.12 --edge_width 1 \
  --target_low_weight 2.0 --target_high_weight 1.0 \
  --source_low_repel_weight 0.5 --source_high_repel_weight 0.5 \
  --diffusion_weight 3.0 --lpips_weight 1.0 --lpips_tau 0.005 \
  --resize_height 64 --random_start --report_lpips --device "$DEVICE" \
  2>&1 | tee "$RUN_ROOT/logs/protection.log"
