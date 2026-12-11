#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python_bin="${JANUSVLN_ENV:-$repo_root/.venv-janusvln}/bin/python"
source_dir="${JANUSVLN_SOURCE:-$repo_root/.model-sources/JanusVLN}"
asset_dir="${JANUSVLN_ASSETS:-$repo_root/checkpoints/JanusVLN}"
[[ -x "$python_bin" ]] || { echo 'Run policy/JanusVLN/install.sh first.' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
# Remaining arguments are shared CLI overrides, e.g. host=0.0.0.0 port=19002.
variant="${JANUSVLN_VARIANT:-base}"
case "$variant" in
  base) config=policy/JanusVLN/deploy.yml; checkpoint=checkpoint ;;
  extra) config=policy/JanusVLN/deploy-extra.yml; checkpoint=extra ;;
  *) echo 'JANUSVLN_VARIANT must be base or extra' >&2; exit 2 ;;
esac
exec "$python_bin" setup_policy_server.py --config-path "$config" \
  --overrides "source_path=$source_dir" "model_path=$asset_dir/$checkpoint" \
  "$@"
