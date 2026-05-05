#!/usr/bin/env bash
set -euo pipefail

FUSER=./fuse_embeddings_by_id.py

SINGLE_DIR="lapse_single_embedding_npzs"
EXP_DIR="experimental_npzs"
OUT_DIR="lapse_fused_npzs"

mkdir -p "${OUT_DIR}"

echo "[+] Using SINGLE_DIR=${SINGLE_DIR}"
echo "[+] Using EXP_DIR=${EXP_DIR}"
echo "[+] Using OUT_DIR=${OUT_DIR}"
echo "[+] Fuser script: ${FUSER}"
echo

# --------- helper for nice echo + call ----------
run_fuse() {
  local out_npz="$1"; shift
  local names=("$@")

  echo "[+] Fusing into: ${OUT_DIR}/${out_npz}"
  echo "    Inputs:"
  for f in "${names[@]}"; do
    echo "      - ${f}"
  done
  echo

  # build --names list (family labels) from basenames or override manually
  # Here we derive them from filenames by stripping directory + extension
  local labels=()
  for f in "${names[@]}"; do
    local base
    base="$(basename "${f}")"
    labels+=("${base%.npz}")
  done

  python "${FUSER}" \
    --npz "${names[@]}" \
    --output "${OUT_DIR}/${out_npz}" \
    --use-xn \
    --normalize-blocks \
    --names "${labels[@]}"

  echo
}

# ============================================================
# 1) Function Classification Asymmetric Voting (NO SLICES)
# ============================================================

SBERT_FC="${SINGLE_DIR}/sbert_no_slice_embeds_juliet_all_ft_verify.npz"
CODEBERT_FC="${SINGLE_DIR}/codebert_no_slices_embeds_juliet_all_ft_verify.npz"
CODET5_FC="CodeT5/codet5_juliet_all_no_slices_ft.npz"
#CODET5_FC="${EXP_DIR}/codet5_juliet_all_no_slices_embeds.npz"
#PLBART_FC="${EXP_DIR}/plbart_juliet_all_no_slices_embeds.npz"
#STARCODER_FC="${EXP_DIR}/starcoder_no_slices_embeds.npz"

echo "==============================================="
echo "[+] Function Classification Asymmetric Voting (no slices)"
echo "==============================================="

# SBERT + CodeBERT
#run_fuse "sbert_codebert_funcav_fused.npz" \
#  "${SBERT_FC}" "${CODEBERT_FC}"

# SBERT + CodeT5
run_fuse "sbert_codet5_funcav_fused_ft.npz" \
  "${SBERT_FC}" "${CODET5_FC}"

# CodeT5 + CodeBERT
run_fuse "codet5_codebert_funcav_fused_ft.npz" \
  "${CODET5_FC}" "${CODEBERT_FC}"

# SBERT + CodeBERT + CodeT5
run_fuse "sbert_codebert_codet5_funcav_fused_ft.npz" \
  "${SBERT_FC}" "${CODEBERT_FC}" "${CODET5_FC}"

# SBERT + CodeBERT + PLBART
#run_fuse "sbert_codebert_plbart_funcav_fused.npz" \
#  "${SBERT_FC}" "${CODEBERT_FC}" "${PLBART_FC}"

# SBERT + CodeBERT + StarCoder
#run_fuse "sbert_codebert_starcoder_funcav_fused.npz" \
#  "${SBERT_FC}" "${CODEBERT_FC}" "${STARCODER_FC}"

# ============================================================
# 2) LAPSE (SLICES ONLY)
# ============================================================

SBERT_LAPSE="${SINGLE_DIR}/sbert_slice_embeds_juliet_all_ft_verify.npz"
CODEBERT_LAPSE="${SINGLE_DIR}/codebert_slices_embeds_juliet_all_ft_verify.npz"
CODET5_LAPSE="CodeT5/codet5_juliet_all_slices_ft.npz"
#CODET5_LAPSE="${EXP_DIR}/codet5_juliet_all_slices_embeds.npz"
#PLBART_LAPSE="${EXP_DIR}/plbart_juliet_all_slices_embeds.npz"
#STARCODER_LAPSE="${EXP_DIR}/starcoder_slices_embeds.npz"

echo "==============================================="
echo "[+] LAPSE (slices)"
echo "==============================================="

# SBERT + CodeBERT
#run_fuse "sbert_codebert_lapse_fused.npz" \
#  "${SBERT_LAPSE}" "${CODEBERT_LAPSE}"

 # SBERT + CodeT5
run_fuse "sbert_codet5_lapse_fused.npz" \
  "${SBERT_LAPSE}" "${CODET5_LAPSE}"

# CodeT5 + CodeBERT
run_fuse "codet5_codebert_lapse_fused.npz" \
  "${CODET5_LAPSE}" "${CODEBERT_LAPSE}"

# SBERT + CodeBERT + CodeT5
run_fuse "sbert_codebert_codet5_lapse_fused_ft.npz" \
  "${SBERT_LAPSE}" "${CODEBERT_LAPSE}" "${CODET5_LAPSE}"

# SBERT + CodeBERT + PLBART
#run_fuse "sbert_codebert_plbart_lapse_fused.npz" \
#  "${SBERT_LAPSE}" "${CODEBERT_LAPSE}" "${PLBART_LAPSE}"

# SBERT + CodeBERT + StarCoder
#un_fuse "sbert_codebert_starcoder_lapse_fused.npz" \
#  "${SBERT_LAPSE}" "${CODEBERT_LAPSE}" "${STARCODER_LAPSE}"

echo "[+] All fusion combinations completed."
