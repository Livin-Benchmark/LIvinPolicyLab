#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
env_dir="${INTERNVLA_ENV:-$repo_root/.venv-internvla-n1-navdp}"
source_dir="${INTERNVLA_SOURCE:-$repo_root/.model-sources/InternNav-InternVLAN1NavDP}"
asset_dir="${INTERNVLA_ASSETS:-$repo_root/checkpoints/InternVLA-N1-w-NavDP}"
uv_bin="${UV_BIN:-uv}"
command -v "$uv_bin" >/dev/null
if [[ ! -d "$env_dir" ]]; then
  "$uv_bin" venv --python 3.10 "$env_dir"
fi
python_bin="$env_dir/bin/python"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 10), "InternVLA-N1 requires Python 3.10"'
revision="$("$python_bin" -c 'import json; print(json.load(open("policy/InternVLAN1NavDP/assets.json"))["source_revision"])')"
if [[ ! -d "$source_dir" ]]; then
  mkdir -p "$(dirname "$source_dir")"
  git init "$source_dir"
  git -C "$source_dir" remote add origin https://github.com/InternRobotics/InternNav.git
fi
if ! git -C "$source_dir" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$source_dir" fetch --depth 1 origin "$revision"
  git -C "$source_dir" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$revision" ]] || {
  echo 'Source revision mismatch; select a fresh INTERNVLA_SOURCE directory.' >&2; exit 1;
}
[[ -z "$(git -C "$source_dir" status --porcelain --untracked-files=no)" ]] || {
  echo 'InternNav source has local modifications.' >&2; exit 1;
}
"$uv_bin" pip install --python "$python_bin" -r policy/InternVLAN1NavDP/requirements.txt
"$uv_bin" pip install --python "$python_bin" --no-deps \
  'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
"$uv_bin" pip install --python "$python_bin" --no-deps -e .
"$uv_bin" pip check --python "$python_bin"
"$python_bin" -m policy.InternVLAN1NavDP.prepare_assets --root "$asset_dir"
printf 'Installed InternVLA-N1 with NavDP. Launch with policy/InternVLAN1NavDP/setup_eval_policy_server.sh\n'
