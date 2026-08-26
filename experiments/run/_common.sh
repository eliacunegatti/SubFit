#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_ROOT}/outdir}"
CACHE_DIR="${CACHE_DIR:-${PROJECT_ROOT}/llm_weights}"

mkdir -p \
  "${RESULTS_DIR}" \
  "${CACHE_DIR}" \
  "${CACHE_DIR}/modules" \
  "${CACHE_DIR}/xet" \
  "${CACHE_DIR}/assets" \
  "${CACHE_DIR}/xdg"

export HF_HOME="${HF_HOME:-${CACHE_DIR}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${CACHE_DIR}}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${CACHE_DIR}}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${CACHE_DIR}}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-${CACHE_DIR}/modules}"
export HF_XET_CACHE="${HF_XET_CACHE:-${CACHE_DIR}/xet}"
export HF_ASSETS_CACHE="${HF_ASSETS_CACHE:-${CACHE_DIR}/assets}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_DIR}/xdg}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ -z "${HF_TOKEN:-}" && -f "${HOME}/.hf_token" ]]; then
  export HF_TOKEN="$(<"${HOME}/.hf_token")"
fi

if [[ -n "${HF_TOKEN:-}" ]]; then
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi
