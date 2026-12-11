#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python_bin="${OMNINAV_ENV:-$repo_root/.venv-omninav}/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ -n "${OMNINAV_TRANSFORMERS:-}" ]]; then export PYTHONPATH="$OMNINAV_TRANSFORMERS:${PYTHONPATH:-}"; fi
exec "$python_bin" setup_policy_server.py --config-path policy/OmniNav/deploy.yml --overrides "source_path=${OMNINAV_SOURCE:-$repo_root/.model-sources/OmniNav}" "model_path=${OMNINAV_ASSETS:-$repo_root/checkpoints/OmniNav}" "$@"
