#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python_bin="${UNINAVID_ENV:-$repo_root/.venv-uninavid}/bin/python"
source_dir="${UNINAVID_SOURCE:-$repo_root/.model-sources/UniNaVid}"
asset_dir="${UNINAVID_ASSETS:-$repo_root/checkpoints/UniNaVid}"
[[ -x "$python_bin" ]] || { echo 'Run policy/UniNaVid/install.sh first.' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" setup_policy_server.py --config-path policy/UniNaVid/deploy.yml \
  --overrides "model_path=$asset_dir/uninavid-7b-full-224-video-fps-1-grid-2" \
  "vision_checkpoint=$asset_dir/eva_vit_g.pth" \
  "image_processor=$asset_dir/processor/clip-patch14-224" "$@"
