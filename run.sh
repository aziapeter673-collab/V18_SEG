#!/usr/bin/env bash
set -Eeuo pipefail
REPO=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$REPO"
unset DS_CEPH_DIR
usage() {
    echo 'Usage: bash run.sh {check|preflight|smoke|train|eval-smoke|eval}'
    echo '  eval and eval-smoke accept [--checkpoint PATH]'
}
MODE=${1:-help}
shift || true
PY=${V18_MEDSAM3_PYTHON:-python}
case "$MODE" in
    help|-h|--help) usage; exit 0 ;;
    check) exec "$PY" -B -m unittest discover -s tests -v ;;
    eval|eval-smoke) ;;
    preflight|train|smoke) if (( $# )); then usage >&2; exit 2; fi ;;
    *) usage >&2; exit 2 ;;
esac
export V18_RETRAIN_OUTPUT_ROOT=${V18_RETRAIN_OUTPUT_ROOT:-"$REPO/work_dirs"}
mkdir -p -- "$V18_RETRAIN_OUTPUT_ROOT"
V18_RETRAIN_OUTPUT_ROOT=$(cd "$V18_RETRAIN_OUTPUT_ROOT" && pwd -P)
RUN_DIR=$(mktemp -d "$V18_RETRAIN_OUTPUT_ROOT/V18_AT1_${MODE}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
LOG="$RUN_DIR/console.log"
finish() {
    local status=$?
    trap - EXIT
    printf 'MODE=%s EXIT=%d\n' "$MODE" "$status" | tee -a "$LOG" "$RUN_DIR/EXIT_STATUS.txt"
    exit "$status"
}
trap finish EXIT

main() {
    echo "RUN_DIR=$RUN_DIR"
    echo "MODE=$MODE"
    SHARED=${RJ_FLL_SHARED_ROOT:-"$REPO/private"}
    export RJ_FLL_SHARED_ROOT="$SHARED"
    export RJ_FLL_ANNOTATIONS_DIR=${RJ_FLL_ANNOTATIONS_DIR:-"$SHARED/data/RJ_FLL_Sa2VA_annotations"}
    export RJ_FLL_IMAGE_ROOT=${RJ_FLL_IMAGE_ROOT:-"$SHARED/data/RJ_FLL_mpMRI"}
    export RJ_FLL_MASK_ROOT=${RJ_FLL_MASK_ROOT:-"$SHARED/data/mask"}
    export RJ_FLL_DCE_MANIFEST=${RJ_FLL_DCE_MANIFEST:-"$SHARED/dce_v1_manifest.tsv"}
    export SA2VA_LINGSHU_PATH=${SA2VA_LINGSHU_PATH:-"$SHARED/pretrained/lingshu/Lingshu-7B"}
    export MEDSAM3_SAM3_CKPT=${MEDSAM3_SAM3_CKPT:-"$SHARED/compare/medsam/sam3.pt"}
    export MEDSAM3_AUTHOR_LORA_CKPT=${MEDSAM3_AUTHOR_LORA_CKPT:-"$SHARED/compare/medsam/best_lora_weights.pt"}
    SAM3_SOURCE=${MEDSAM3_SOURCE_DIR:-"$REPO/external/MedSAM3"}
    export PYTHONPATH="$REPO:$REPO/tools:$SAM3_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
    RUNTIME=${V18_RETRAIN_RUNTIME:-"$REPO/.runtime"}
    export RJ_FLL_INDEX_CACHE_DIR=${RJ_FLL_INDEX_CACHE_DIR:-"$RUNTIME/index"}
    export RJ_FLL_AUX_PREFLIGHT_FILE="$RUN_DIR/preflight.json"
    source scripts/protocol.sh
    mkdir -p "$RJ_FLL_INDEX_CACHE_DIR" "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
    for file in "$SAM3_SOURCE/sam3/model_builder.py" "$SAM3_SOURCE/lora_layers.py" \
                "$SAM3_SOURCE/sam3/assets/bpe_simple_vocab_16e6.txt.gz" \
                "$SA2VA_LINGSHU_PATH/config.json" "$MEDSAM3_SAM3_CKPT" "$MEDSAM3_AUTHOR_LORA_CKPT" \
                "$RJ_FLL_DCE_MANIFEST" "$RJ_FLL_ANNOTATIONS_DIR/slice_annotations.jsonl" \
                "$RJ_FLL_ANNOTATIONS_DIR/label_ontology.json"; do
        if [[ ! -f "$file" ]]; then echo "Missing file: $file (see docs/REPRODUCE.md)" >&2; return 1; fi
    done
    for folder in "$RJ_FLL_IMAGE_ROOT" "$RJ_FLL_MASK_ROOT"; do
        if [[ ! -d "$folder" ]]; then echo "Missing directory: $folder" >&2; return 1; fi
    done
    case "$MODE" in
        eval|eval-smoke)
            local stage=val
            if [[ "$MODE" == eval-smoke ]]; then stage=smoke; fi
            "$PY" -B -u tools/at1/evaluate.py "$stage" --config "$CONFIG" --output-dir "$RUN_DIR" "$@"
            ;;
        *) source scripts/train.sh ;;
    esac
}
main "$@" 2>&1 | tee -a "$LOG"
