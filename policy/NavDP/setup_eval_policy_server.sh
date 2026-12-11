#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python_bin="${NAVDP_ENV:-$repo_root/.venv-navdp}/bin/python"
[[ -x "$python_bin" ]] || { echo 'Run policy/NavDP/install.sh first.' >&2; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
exec "$python_bin" setup_policy_server.py --config-path policy/NavDP/deploy.yml --overrides \
  "source_path=${NAVDP_SOURCE:-${NAVDP_REPO:-$repo_root/.model-sources/NavDP}/baselines/navdp}" \
  "model_path=${NAVDP_ASSETS:-$repo_root/checkpoints/NavDP/navdp_pretrain.ckpt}" "$@"
