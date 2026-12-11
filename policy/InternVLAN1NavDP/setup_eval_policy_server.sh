#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python_bin="${INTERNVLA_ENV:-$repo_root/.venv-internvla-n1-navdp}/bin/python"
source_dir="${INTERNVLA_SOURCE:-$repo_root/.model-sources/InternNav-InternVLAN1NavDP}"
asset_dir="${INTERNVLA_ASSETS:-$repo_root/checkpoints/InternVLA-N1-w-NavDP}"
[[ -x "$python_bin" ]] || { echo 'Run policy/InternVLAN1NavDP/install.sh first.' >&2; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
exec "$python_bin" setup_policy_server.py --config-path policy/InternVLAN1NavDP/deploy.yml \
  --overrides "source_path=$source_dir" "model_path=$asset_dir/checkpoint" \
  "backbone_path=$asset_dir/backbone/depth_anything_v2_vits.pth" "$@"
