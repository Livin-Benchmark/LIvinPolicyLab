#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python_bin="${XNAVDP_ENV:-$repo_root/.venv-xnavdp}/bin/python"
[[ -x "$python_bin" ]] || { echo 'Run policy/XNavDP/install.sh first.' >&2; exit 1; }
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
exec "$python_bin" setup_policy_server.py --config-path policy/XNavDP/deploy.yml --overrides \
  "source_path=${XNAVDP_SOURCE:-${XNAVDP_REPO:-$repo_root/.model-sources/XNavDP}/baselines/x-navdp/eval/src}" \
  "model_path=${XNAVDP_ASSETS:-$repo_root/checkpoints/XNavDP/x-navdp_posttrain.ckpt}" "$@"
