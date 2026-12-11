#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python_bin="${OMNINAV_POINTNAV_ENV:-$repo_root/.venv-omninav-pointnav}/bin/python"
[[ -x "$python_bin" ]] || { echo 'Run policy/OmniNavPointNav/install.sh first.' >&2; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
exec "$python_bin" setup_policy_server.py --config-path policy/OmniNavPointNav/deploy.yml --overrides \
  "source_path=${OMNINAV_POINTNAV_SOURCE:-$repo_root/.model-sources/OmniNavPointNav}" \
  "model_path=${OMNINAV_POINTNAV_ASSETS:-$repo_root/checkpoints/OmniNavPointNav}" "$@"
