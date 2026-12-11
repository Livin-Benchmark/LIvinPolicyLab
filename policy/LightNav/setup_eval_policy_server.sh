#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python_bin="${LIGHTNAV_ENV:-$repo_root/.venv-lightnav0}/bin/python"
source_dir="${LIGHTNAV_SOURCE:-$repo_root/.model-sources/LightNav-0}"
asset_dir="${LIGHTNAV_ASSETS:-$repo_root/checkpoints/LightNav}"
[[ -x "$python_bin" ]] || { echo 'Run policy/LightNav/install.sh first.' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$source_dir/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" setup_policy_server.py --config-path policy/LightNav/deploy.yml \
  --overrides "model_path=$asset_dir" "$@"
