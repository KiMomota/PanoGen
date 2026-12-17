#!/usr/bin/env bash
set -euo pipefail

# End-to-end example script for a multi-view scene:
#   1. Export per-view sparse ERP layout with Pano360
#   2. Fine-tune SD2 Inpainting + PositionContextEncoder
#   3. Generate multi-seed panorama candidates
#   4. Rank candidates with LoFTR correspondence matching (Paper S1.9)

PANOGEN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
PANO360_ROOT="${PANO360_ROOT:-${PANOGEN_ROOT}/../Pano360}"
PANO360_CKPT="${PANO360_CKPT:-${PANO360_ROOT}/model/vggt_omega_1b_512.pt}"

IMAGE_FOLDER="${IMAGE_FOLDER:-${PANOGEN_ROOT}/inputs/littleplane_3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PANOGEN_ROOT}/outputs/littleplane_3}"
REFERENCE_PANO="${REFERENCE_PANO:-}"

LAYOUT_DIR="${OUTPUT_ROOT}/layout_dynamic"
TRAINING_DIR="${OUTPUT_ROOT}/training"
RESULT_DIR="${OUTPUT_ROOT}/result"

MODEL_ID="${MODEL_ID:-sd2-community/stable-diffusion-2-inpainting}"
MODEL_REVISION="${MODEL_REVISION:-5f74973cbb64c8568780732c17f43eb269d63a0d}"
TRAIN_STEPS="${TRAIN_STEPS:-4000}"
GPU_LIST="${PANOGEN_GPUS:-0,1}"
PROCESS_COUNT="${PANOGEN_PROCESSES:-2}"
PER_DEVICE_BATCH="${PANOGEN_PER_DEVICE_BATCH:-16}"
ACCUMULATION_STEPS="${PANOGEN_ACCUMULATION_STEPS:-1}"
INFERENCE_STEPS="${PANOGEN_INFERENCE_STEPS:-50}"
SEED_START="${PANOGEN_SEED_START:-1234}"
SEED_COUNT="${PANOGEN_SEED_COUNT:-10}"
LOCAL_ONLY_FLAG="${LOCAL_FILES_ONLY:+--local-files-only}"

PRIMARY_GPU="${GPU_LIST%%,*}"
cd "${PANOGEN_ROOT}"

CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "${PYTHON_BIN}" prepare_layout.py \
  --image-folder "${IMAGE_FOLDER}" \
  --output-dir "${LAYOUT_DIR}" \
  --pano360-root "${PANO360_ROOT}" \
  --checkpoint "${PANO360_CKPT}" \
  --device cuda \
  --image-resolution 256

CUDA_VISIBLE_DEVICES="${GPU_LIST}" "${PYTHON_BIN}" -m accelerate.commands.launch \
  --num_processes "${PROCESS_COUNT}" \
  train.py \
  --metadata "${LAYOUT_DIR}/metadata.json" \
  --output-dir "${TRAINING_DIR}" \
  --model "${MODEL_ID}" \
  --model-revision "${MODEL_REVISION}" \
  ${LOCAL_ONLY_FLAG} \
  --max-train-steps "${TRAIN_STEPS}" \
  --per-device-batch-size "${PER_DEVICE_BATCH}" \
  --gradient-accumulation-steps "${ACCUMULATION_STEPS}" \
  --mixed-precision fp16 \
  --gradient-checkpointing

mkdir -p "${RESULT_DIR}"
GENERATED_FILES=()
for ((offset = 0; offset < SEED_COUNT; offset++)); do
  seed=$((SEED_START + offset))
  output_path="${RESULT_DIR}/seed_${seed}.png"
  CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "${PYTHON_BIN}" generate.py \
    --metadata "${LAYOUT_DIR}/metadata.json" \
    --checkpoint "${TRAINING_DIR}/checkpoint-final.pt" \
    --output "${output_path}" \
    --device cuda \
    --steps "${INFERENCE_STEPS}" \
    --overlap 0.2 \
    --guidance-scale 1.5 \
    --composition-mode generated_only \
    --seed "${seed}" \
    ${LOCAL_ONLY_FLAG}
  GENERATED_FILES+=("${output_path}")
done

# Optional: Paper S1.9 LoFTR correspondence-based seed selection
if [[ -n "${REFERENCE_PANO}" ]]; then
  CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" "${PYTHON_BIN}" select_seed.py \
    --reference "${REFERENCE_PANO}" \
    --metadata "${LAYOUT_DIR}/metadata.json" \
    --generated "${GENERATED_FILES[@]}" \
    --output-json "${RESULT_DIR}/loftr_selection.json" \
    --device cuda
fi
