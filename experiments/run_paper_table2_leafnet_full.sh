#!/usr/bin/env bash
# =============================================================================
# Yan et al. (arXiv:2205.08576) — Table II style experiments on LeafNetBinary5
# (binary, top-5 plants), N=5 clients, ViT-B, Fed-MAE / baselines.
#
# Paper match (Sec. IV-B + Table I Retina for MAE, Table I Retina BEiT for BEiT):
#   - Dirichlet splits: α ∈ {100, 1.0, 0.5} → paper_split_1, paper_split_2, paper_split_3
#   - “Central” column: split_type=central (pooled train.csv)
#   - Fed-MAE SSL: T_p=1600, mask 60%, warmup 5, η=1e-3, B=128 (Table I Retina Fed-MAE)
#   - Fed-BEiT SSL: T_p=1000, mask 40%, warmup 10, η=1.5e-3, B=256 (Table I Retina Fed-BEiT)
#   - Fine-tuning (all except scratch): T_f=100, η=3e-3, B=256 (Sec. IV-B4; use FT_BATCH=64 if OOM)
#   - Scratch row: T_f=1000 (paper footnote Table II)
#   - ViT-B backbone, E=1 local epoch, AdamW β=(0.9,0.999), cosine decay 0.05 min_lr
#
# Usage:
#   export CUDA_VISIBLE_DEVICES=0
#   export N_GPUS=1
#   # optional quick test:
#   # export PAPER_FAST=1   # T_p=2, T_f=2, small batch (NOT for publication)
#   bash experiments/run_paper_table2_leafnet_full.sh all
#
# Stages: download_weights | mae_pre | mae_ft | scratch | imagenet_mae | imagenet_supervised |
#         imagenet_beit | beit_pre | beit_ft | all
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${REPO_ROOT}/src/ssl_fl"
DATA="${REPO_ROOT}/data/LeafNetBinary5"
CODE_MAE="${ROOT}/fed_mae"
CODE_BEIT="${ROOT}/fed_beit"
CKPT="${COMP}/paper_checkpoints"
RUN="${COMP}/paper_runs"
mkdir -p "${CKPT}" "${RUN}"
RUN_META="${RUN}/run_manifest.jsonl"

N_GPUS="${N_GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-29600}"
# Use a Python that has torch (override with export PYTHON=...)
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "/home/mehak/miniconda3/envs/ssfl/bin/python" ]]; then
    PYTHON="/home/mehak/miniconda3/envs/ssfl/bin/python"
  else
    PYTHON="$(command -v python3 || true)"
  fi
fi

if [[ "${PAPER_FAST:-0}" == "1" && "${ALLOW_FAST_OVERRIDE:-0}" != "1" ]]; then
  echo "PAPER_FAST=1 is blocked for strict paper runs."
  echo "Unset PAPER_FAST (or export ALLOW_FAST_OVERRIDE=1 for smoke-only runs)."
  exit 1
fi

# --- Paper hyperparameters (Retina row Table I + Sec. IV-B) ---
if [[ "${PAPER_FAST:-0}" == "1" ]]; then
  MAE_PRE_R=2
  BEIT_PRE_R=2
  FT_R=2
  SCRATCH_FT_R=4
  MAE_PRE_SAVE_FREQ=1
  BEIT_FT_WARMUP=0
  # Small batches so a smoke run fits on a busy 24GB GPU (other processes may hold VRAM).
  MAE_PRE_BS="${MAE_PRE_BS:-8}"
  BEIT_PRE_BS="${BEIT_PRE_BS:-8}"
  FT_BS="${FT_BS:-16}"
  BEIT_PRE_BLR="${BEIT_PRE_BLR:-$("${PYTHON:-python3}" -c "print(${BEIT_PRE_BS} * 1.5e-3 / 256.0)")}"
else
  MAE_PRE_R=1600
  BEIT_PRE_R=1000
  FT_R=100
  SCRATCH_FT_R=1000
  MAE_PRE_SAVE_FREQ=50
  BEIT_FT_WARMUP=5
  MAE_PRE_BS=128
  # Fed-BEiT pretrain: VAE + BEiT is VRAM-heavy. Paper Retina uses BS=256 @ lr=1.5e-3; ~24GB
  # GPUs typically need BS<=128 (often 64). Override: export BEIT_PRE_BS=128 BEIT_PRE_BLR=7.5e-4
  BEIT_PRE_BS="${BEIT_PRE_BS:-64}"
  BEIT_PRE_BLR="${BEIT_PRE_BLR:-$("${PYTHON:-python3}" -c "print(${BEIT_PRE_BS} * 1.5e-3 / 256.0)")}"
  FT_BS="${FT_BS:-256}"
fi

# Safer defaults for resumable long jobs (override with env if needed).
MAE_PRE_SAVE_FREQ="${MAE_PRE_SAVE_FREQ:-10}"
FT_SAVE_FREQ="${FT_SAVE_FREQ:-10}"
SCRATCH_SAVE_FREQ="${SCRATCH_SAVE_FREQ:-20}"

MAE_PRE_BLR="1e-3"
MAE_MASK=0.6
BEIT_MASK=0.4
MAE_WARMUP=5
BEIT_WARMUP=10

FT_BLR="3e-3"
FT_LAYER_DECAY=0.75

LAUNCH() {
  local extra=( "$@" )
  # Prefer torch.distributed.run (torchrun) over deprecated torch.distributed.launch.
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=1 \
    "${PYTHON}" -m torch.distributed.run \
      --nproc_per_node="${N_GPUS}" --master_port="${MASTER_PORT}" \
      "${extra[@]}"
}

latest_checkpoint() {
  local dir="$1"
  ls "${dir}"/checkpoint-*.pth 2>/dev/null | sort -V | tail -n 1 || true
}

write_run_metadata() {
  local stage="$1"
  local split="$2"
  local out="$3"
  local resume_ckpt="${4:-}"
  local init_ckpt="${5:-}"
  mkdir -p "${RUN}"
  "${PYTHON}" - <<PY
import json, os, datetime
record = {
  "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
  "stage": "${stage}",
  "split": "${split}",
  "output_dir": "${out}",
  "resume_checkpoint": "${resume_ckpt}",
  "init_checkpoint": "${init_ckpt}",
  "paper_fast": os.environ.get("PAPER_FAST", "0"),
  "n_gpus": os.environ.get("N_GPUS", "${N_GPUS}"),
  "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
}
with open("${RUN_META}", "a", encoding="utf-8") as f:
  f.write(json.dumps(record) + "\\n")
PY
}

launch_logged() {
  local out="$1"
  shift
  mkdir -p "${out}"
  local logfile="${out}/log_file.txt"
  LAUNCH "$@" 2>&1 | tee -a "${logfile}"
}

mae_pretrain() {
  local split="$1"
  local out="$2"
  local resume_ckpt
  resume_ckpt="$(latest_checkpoint "${out}")"
  echo ">>> Fed-MAE PRETRAIN split=${split} -> ${out}"
  mkdir -p "${out}"
  if [[ -n "${resume_ckpt}" ]]; then
    echo ">>> Resuming pretrain from ${resume_ckpt}"
  fi
  write_run_metadata "mae_pre" "${split}" "${out}" "${resume_ckpt}"
  launch_logged "${out}" "${CODE_MAE}/run_mae_pretrain_FedAvg.py" \
    --data_path "${DATA}" --data_set LeafNet \
    --output_dir "${out}" \
    --blr "${MAE_PRE_BLR}" --batch_size "${MAE_PRE_BS}" \
    --save_ckpt_freq "${MAE_PRE_SAVE_FREQ}" \
    --max_communication_rounds "${MAE_PRE_R}" \
    --split_type "${split}" \
    --mask_ratio "${MAE_MASK}" \
    --model mae_vit_base_patch16 \
    --warmup_epochs "${MAE_WARMUP}" \
    --weight_decay 0.05 \
    --norm_pix_loss \
    --n_clients 5 --E_epoch 1 --num_local_clients -1 \
    ${resume_ckpt:+--resume "${resume_ckpt}"}
}

mae_finetune() {
  local split="$1"
  local ckpt="$2"
  local out="$3"
  local resume_ckpt
  resume_ckpt="$(latest_checkpoint "${out}")"
  echo ">>> Fed-MAE FINETUNE split=${split} ckpt=${ckpt} -> ${out}"
  mkdir -p "${out}"
  if [[ -n "${resume_ckpt}" ]]; then
    echo ">>> Resuming finetune from ${resume_ckpt}"
  fi
  write_run_metadata "mae_ft" "${split}" "${out}" "${resume_ckpt}" "${ckpt}"
  launch_logged "${out}" "${CODE_MAE}/run_class_finetune_FedAvg.py" \
    --data_path "${DATA}" --data_set LeafNet \
    --finetune "${ckpt}" \
    --nb_classes 2 \
    --output_dir "${out}" \
    --save_ckpt_freq "${FT_SAVE_FREQ}" \
    --model vit_base_patch16 \
    --batch_size "${FT_BS}" \
    --split_type "${split}" \
    --blr "${FT_BLR}" --layer_decay "${FT_LAYER_DECAY}" \
    --weight_decay 0.05 --drop_path 0.1 --reprob 0.25 \
    --mixup 0.8 --cutmix 1.0 \
    --n_clients 5 --E_epoch 1 --max_communication_rounds "${FT_R}" --num_local_clients -1 \
    ${resume_ckpt:+--resume "${resume_ckpt}"}
}

mae_finetune_scratch() {
  local split="$1"
  local out="$2"
  local resume_ckpt
  resume_ckpt="$(latest_checkpoint "${out}")"
  echo ">>> SCRATCH (no pretrain) FINETUNE split=${split} rounds=${SCRATCH_FT_R} -> ${out}"
  mkdir -p "${out}"
  if [[ -n "${resume_ckpt}" ]]; then
    echo ">>> Resuming scratch finetune from ${resume_ckpt}"
  fi
  write_run_metadata "scratch_ft" "${split}" "${out}" "${resume_ckpt}"
  launch_logged "${out}" "${CODE_MAE}/run_class_finetune_FedAvg.py" \
    --data_path "${DATA}" --data_set LeafNet \
    --nb_classes 2 \
    --output_dir "${out}" \
    --save_ckpt_freq "${SCRATCH_SAVE_FREQ}" \
    --model vit_base_patch16 \
    --batch_size "${FT_BS}" \
    --split_type "${split}" \
    --blr "${FT_BLR}" --layer_decay "${FT_LAYER_DECAY}" \
    --weight_decay 0.05 --drop_path 0.1 --reprob 0.25 \
    --mixup 0.8 --cutmix 1.0 \
    --n_clients 5 --E_epoch 1 --max_communication_rounds "${SCRATCH_FT_R}" --num_local_clients -1 \
    ${resume_ckpt:+--resume "${resume_ckpt}"}
}

mae_finetune_imagenet_init() {
  local split="$1"
  local ckpt="$2"
  local out="$3"
  mae_finetune "${split}" "${ckpt}" "${out}"
}

ensure_supervised_imagenet_vit_ckpt() {
  local dst="${CKPT}/vit_imagenet_supervised_base.pth"
  if [[ -f "${dst}" ]]; then
    local sz
    sz="$(stat -c%s "${dst}" 2>/dev/null || echo 0)"
    if [[ "${sz}" -gt 1048576 ]]; then
      echo "Have supervised ImageNet ViT checkpoint: ${dst}" >&2
      echo "${dst}"
      return 0
    fi
    rm -f "${dst}"
  fi
  echo ">>> Building supervised ImageNet ViT-B checkpoint (timm, ~330MB download first time)..." >&2
  mkdir -p "${CKPT}"
  TORCH_HOME="${COMP}/.torch_hub" "${PYTHON}" "${COMP}/export_timm_supervised_vit_checkpoint.py" -o "${dst}" >&2
  echo "${dst}"
}

mae_finetune_supervised_imagenet_init() {
  local split="$1"
  local ckpt="$2"
  local out="$3"
  local resume_ckpt
  resume_ckpt="$(latest_checkpoint "${out}")"
  echo ">>> IMAGENET SUPERVISED ViT FINETUNE split=${split} ckpt=${ckpt} -> ${out} (--cls_token / no global pool)"
  mkdir -p "${out}"
  if [[ -n "${resume_ckpt}" ]]; then
    echo ">>> Resuming finetune from ${resume_ckpt}"
  fi
  write_run_metadata "imagenet_supervised_ft" "${split}" "${out}" "${resume_ckpt}" "${ckpt}"
  launch_logged "${out}" "${CODE_MAE}/run_class_finetune_FedAvg.py" \
    --data_path "${DATA}" --data_set LeafNet \
    --finetune "${ckpt}" \
    --nb_classes 2 \
    --output_dir "${out}" \
    --save_ckpt_freq "${FT_SAVE_FREQ}" \
    --model vit_base_patch16 \
    --cls_token \
    --batch_size "${FT_BS}" \
    --split_type "${split}" \
    --blr "${FT_BLR}" --layer_decay "${FT_LAYER_DECAY}" \
    --weight_decay 0.05 --drop_path 0.1 --reprob 0.25 \
    --mixup 0.8 --cutmix 1.0 \
    --n_clients 5 --E_epoch 1 --max_communication_rounds "${FT_R}" --num_local_clients -1 \
    ${resume_ckpt:+--resume "${resume_ckpt}"}
}

beit_pretrain() {
  local split="$1"
  local out="$2"
  local vae="${BEIT_VAE_WEIGHTS:-}"
  local resume_ckpt
  resume_ckpt="$(latest_checkpoint "${out}")"
  if [[ ! -d "${vae}" ]]; then
    echo "ERROR: Fed-BEiT pretraining needs DALL-E tokenizer weights."
    echo "  Set BEIT_VAE_WEIGHTS to a directory containing the discrete VAE (see fed_beit default)."
    echo "  Skipping BEiT pretrain."
    return 1
  fi
  echo ">>> Fed-BEiT PRETRAIN split=${split} -> ${out}"
  mkdir -p "${out}"
  if [[ -n "${resume_ckpt}" ]]; then
    echo ">>> Resuming BEiT pretrain from ${resume_ckpt}"
  fi
  write_run_metadata "beit_pre" "${split}" "${out}" "${resume_ckpt}" ""
  launch_logged "${out}" "${CODE_BEIT}/run_beit_pretrain_FedAvg.py" \
    --data_path "${DATA}" --data_set LeafNet \
    --output_dir "${out}" \
    --discrete_vae_weight_path "${vae}" \
    --lr "${BEIT_PRE_BLR}" --batch_size "${BEIT_PRE_BS}" \
    --save_ckpt_freq 50 \
    --max_communication_rounds "${BEIT_PRE_R}" \
    --split_type "${split}" \
    --mask_ratio "${BEIT_MASK}" \
    --model beit_base_patch16_224_8k_vocab \
    --warmup_epochs "${BEIT_WARMUP}" \
    --weight_decay 0.05 \
    --n_clients 5 --E_epoch 1 --num_local_clients -1 \
    ${resume_ckpt:+--resume "${resume_ckpt}"}
}

beit_finetune() {
  local split="$1"
  local ckpt="$2"
  local out="$3"
  local resume_ckpt
  resume_ckpt="$(latest_checkpoint "${out}")"
  echo ">>> Fed-BEiT FINETUNE split=${split} -> ${out}"
  mkdir -p "${out}"
  if [[ -n "${resume_ckpt}" ]]; then
    echo ">>> Resuming BEiT finetune from ${resume_ckpt}"
  fi
  write_run_metadata "beit_ft" "${split}" "${out}" "${resume_ckpt}" "${ckpt}"
  launch_logged "${out}" "${CODE_BEIT}/run_class_finetune_FedAvg.py" \
    --data_path "${DATA}" --data_set LeafNet \
    --finetune "${ckpt}" \
    --nb_classes 2 \
    --output_dir "${out}" \
    --save_ckpt_freq "${FT_SAVE_FREQ}" \
    --model beit_base_patch16_224 \
    --batch_size "${FT_BS}" \
    --split_type "${split}" \
    --lr "${FT_BLR}" --layer_decay "${FT_LAYER_DECAY}" \
    --warmup_epochs "${BEIT_FT_WARMUP}" \
    --weight_decay 0.05 --drop_path 0.1 \
    --n_clients 5 --E_epoch 1 --max_communication_rounds "${FT_R}" --num_local_clients -1 \
    ${resume_ckpt:+--resume "${resume_ckpt}"}
}

# Download without assuming curl is installed (wget or Python fallback).
download_file() {
  local url="$1"
  local dst="$2"
  if [[ -f "${dst}" ]]; then
    # Treat tiny files as corrupted partial downloads.
    local sz
    sz="$(stat -c%s "${dst}" 2>/dev/null || echo 0)"
    if [[ "${sz}" -gt 1048576 ]]; then
      echo "Have ${dst}"
      return 0
    fi
    echo "Found suspiciously small file (${sz} bytes), re-downloading: ${dst}"
    rm -f "${dst}"
  fi
  mkdir -p "$(dirname "${dst}")"
  echo "Downloading -> ${dst}"
  if command -v wget >/dev/null 2>&1; then
    if wget -q --show-progress -O "${dst}" "${url}"; then return 0; fi
    echo "wget failed, trying Python..."
  fi
  if command -v curl >/dev/null 2>&1; then
    if curl -fL --retry 3 -o "${dst}" "${url}"; then return 0; fi
    echo "curl failed, trying Python..."
  fi
  "${PYTHON:-python3}" -c "
import urllib.request, sys
url, path = sys.argv[1], sys.argv[2]
urllib.request.urlretrieve(url, path)
print('Saved', path)
" "${url}" "${dst}"
  local final_sz
  final_sz="$(stat -c%s "${dst}" 2>/dev/null || echo 0)"
  if [[ "${final_sz}" -le 1048576 ]]; then
    echo "ERROR: Downloaded file too small (${final_sz} bytes): ${dst}"
    return 1
  fi
}

download_imagenet_mae() {
  download_file "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth" \
    "${CKPT}/mae_pretrain_vit_base.pth"
}

download_imagenet_beit() {
  download_file "https://github.com/addf400/files/releases/download/v1.0/beit_base_patch16_224_pt22k.pth" \
    "${CKPT}/beit_base_patch16_224_pt22k.pth"
}

last_mae_pre_ckpt() {
  # Prefer checkpoint-(R-1).pth, otherwise fall back to latest checkpoint in the directory.
  local dir="$1"
  local r="$2"
  local i=$((r - 1))
  local expected="${dir}/checkpoint-${i}.pth"
  if [[ -f "${expected}" ]]; then
    echo "${expected}"
    return 0
  fi
  ls "${dir}"/checkpoint-*.pth 2>/dev/null | sort -V | tail -n 1
}

splits=(central paper_split_1 paper_split_2 paper_split_3)

stage_mae_pre() {
  python3 "${COMP}/paper_dirichlet_leafnet_splits.py" --data_root "${DATA}" || true
  for s in "${splits[@]}"; do
    mae_pretrain "${s}" "${RUN}/mae_pre_${s}"
  done
}

stage_mae_ft() {
  for s in "${splits[@]}"; do
    pre_dir="${RUN}/mae_pre_${s}"
    ckpt="$(last_mae_pre_ckpt "${pre_dir}" "${MAE_PRE_R}")"
    if [[ -z "${ckpt}" || ! -f "${ckpt}" ]]; then
      echo "Missing MAE pretrain checkpoint in ${pre_dir} — run mae_pre first"
      exit 1
    fi
    mae_finetune "${s}" "${ckpt}" "${RUN}/mae_ft_${s}"
  done
}

stage_scratch() {
  for s in "${splits[@]}"; do
    mae_finetune_scratch "${s}" "${RUN}/scratch_ft_${s}"
  done
}

stage_imagenet_mae() {
  download_imagenet_mae
  local ckpt="${CKPT}/mae_pretrain_vit_base.pth"
  for s in "${splits[@]}"; do
    mae_finetune_imagenet_init "${s}" "${ckpt}" "${RUN}/imagenet_mae_ft_${s}"
  done
}

stage_imagenet_supervised() {
  local ckpt
  ckpt="$(ensure_supervised_imagenet_vit_ckpt)"
  for s in "${splits[@]}"; do
    mae_finetune_supervised_imagenet_init "${s}" "${ckpt}" "${RUN}/imagenet_supervised_ft_${s}"
  done
}

stage_beit_pre() {
  for s in "${splits[@]}"; do
    beit_pretrain "${s}" "${RUN}/beit_pre_${s}" || break
  done
}

stage_beit_ft() {
  for s in "${splits[@]}"; do
    pre_dir="${RUN}/beit_pre_${s}"
    ckpt="$(last_mae_pre_ckpt "${pre_dir}" "${BEIT_PRE_R}")"
    if [[ ! -f "${ckpt}" ]]; then echo "Missing ${ckpt}"; exit 1; fi
    beit_finetune "${s}" "${ckpt}" "${RUN}/beit_ft_${s}"
  done
}

stage_imagenet_beit() {
  download_imagenet_beit
  local ckpt="${CKPT}/beit_base_patch16_224_pt22k.pth"
  for s in "${splits[@]}"; do
    beit_finetune "${s}" "${ckpt}" "${RUN}/imagenet_beit_ft_${s}"
  done
}

case "${1:-help}" in
  mae_pre) stage_mae_pre ;;
  mae_ft) stage_mae_ft ;;
  scratch) stage_scratch ;;
  imagenet_mae) stage_imagenet_mae ;;
  imagenet_supervised) stage_imagenet_supervised ;;
  beit_pre) stage_beit_pre ;;
  beit_ft) stage_beit_ft ;;
  imagenet_beit) stage_imagenet_beit ;;
  download_weights) download_imagenet_mae; download_imagenet_beit ;;
  all)
    python3 "${COMP}/paper_dirichlet_leafnet_splits.py" --data_root "${DATA}"
    download_imagenet_mae
    download_imagenet_beit
    stage_mae_pre
    stage_mae_ft
    stage_scratch
    stage_imagenet_mae
    stage_imagenet_supervised
    download_imagenet_beit
    stage_imagenet_beit
    if [[ -n "${BEIT_VAE_WEIGHTS:-}" ]]; then
      stage_beit_pre
      stage_beit_ft
    else
      echo "Skipping Fed-BEiT (set BEIT_VAE_WEIGHTS to run)."
    fi
    echo "Done. Parse logs with:"
    echo "  python3 ${COMP}/parse_paper_logs.py ${RUN}"
    ;;
  help|*)
    echo "Stages: mae_pre | mae_ft | scratch | imagenet_mae | imagenet_supervised | imagenet_beit | beit_pre | beit_ft | download_weights | all"
    echo "See header comments for paper-aligned hyperparameters."
    echo "Fed-BEiT: bash ${COMP}/download_beit_vae_weights.sh && export BEIT_VAE_WEIGHTS=... then beit_pre / beit_ft / all."
    ;;
esac
