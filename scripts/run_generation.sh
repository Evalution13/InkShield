#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

method="${1:-inkshield}"
case "$method" in
  clean)
    style_path="$DATA_ROOT/test"
    laplace_path="$CLEAN_LAPLACE_ROOT"
    generation_root="$RUN_ROOT/generated/clean"
    ;;
  inkshield)
    style_path="$REF_ROOT/adv_root/test"
    laplace_path="$REF_ROOT/laplace_root/test"
    generation_root="$RUN_ROOT/generated/inkshield"
    ;;
  *) printf 'Unknown generation method: %s\n' "$method" >&2; exit 2 ;;
esac
require_dir "$style_path"
require_dir "$laplace_path"
require_file "$WORDS_FILE"
mkdir -p "$RUN_ROOT/logs"
mapfile -t words < "$WORDS_FILE"
"$PYTHON_BIN" -m inkshield.generation.generate_onedm \
  --cfg "$ROOT/configs/onedm_iam64.yaml" --one_dm "$ONE_DM_CHECKPOINT" \
  --generate_type oov_u --style_path "$style_path" --laplace_path "$laplace_path" \
  --reference_manifest "$REFERENCE_MANIFEST" --words "${words[@]}" \
  --dir "$generation_root" --seed "$ONEDM_SEED" --num_workers "$ONEDM_WORKERS" \
  --sample_method ddim --sampling_timesteps 50 --eta 0 --noise_offset 0 \
  --stable_dif_path "${STABLE_DIFFUSION_PATH}" --device "$DEVICE" \
  2>&1 | tee "$RUN_ROOT/logs/generation_$method.log"
check_generation "$generation_root/oov_u"
