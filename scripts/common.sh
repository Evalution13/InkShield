#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-$ROOT/configs/table1.env}"
source "$CONFIG"
cd "$ROOT"
export INKSHIELD_ONEDM_ROOT CUDA_VISIBLE_DEVICES="$CARD"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_ID="${RUN_ID:-table1_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="$OUTPUT_ROOT/$RUN_ID"
MANIFEST_ROOT="$ROOT/manifests"
LIMIT_WRITERS="${LIMIT_WRITERS:-161}"
LIMIT_WORDS="${LIMIT_WORDS:-80}"

if [[ "$LIMIT_WRITERS" != 161 || "$LIMIT_WORDS" != 80 ]]; then
  MANIFEST_ROOT="$RUN_ROOT/manifests_subset"
fi
REFERENCE_MANIFEST="$MANIFEST_ROOT/canonical_one_reference_161.csv"
GALLERY_MANIFEST="$MANIFEST_ROOT/gallery_five_reference_161.csv"
TARGET_POOL_CSV="$MANIFEST_ROOT/target_pool_far_p95.csv"
WORDS_FILE="$MANIFEST_ROOT/oovu_words.txt"
CLEAN_GEN_DIR="${CLEAN_GEN_DIR:-$RUN_ROOT/generated/clean/oov_u}"
REF_ROOT="$RUN_ROOT/references/inkshield"
PROTECTED_GEN_DIR="${PROTECTED_GEN_DIR:-$RUN_ROOT/generated/inkshield/oov_u}"
PROTECTED_REF_ROOT="${PROTECTED_REF_ROOT:-$REF_ROOT/adv_root/test}"
PROTECTED_METRICS_CSV="${PROTECTED_METRICS_CSV:-$REF_ROOT/metrics.csv}"

require_file() {
  [[ -s "$1" ]] || { printf 'Missing file: %s\n' "$1" >&2; exit 2; }
}

require_dir() {
  [[ -d "$1" ]] || { printf 'Missing directory: %s\n' "$1" >&2; exit 2; }
}

check_generation() {
  "$PYTHON_BIN" -m inkshield.table1 check-images --generated "$1" \
    --limit-writers "$LIMIT_WRITERS" --limit-words "$LIMIT_WORDS" "${@:2}"
}
