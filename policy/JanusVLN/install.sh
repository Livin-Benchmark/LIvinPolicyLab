#!/usr/bin/env bash
# JanusVLN inference only: Base and Extra share this isolated environment.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
env_dir="${JANUSVLN_ENV:-$repo_root/.venv-janusvln}"
source_dir="${JANUSVLN_SOURCE:-$repo_root/.model-sources/JanusVLN}"
export PYTHONPYCACHEPREFIX="$repo_root/runs/janusvln/pycache"
asset_dir="${JANUSVLN_ASSETS:-$repo_root/checkpoints/JanusVLN}"
revision=8cfe3129f7af4ca276bd5e38f1fae7e5367a09ec
uv_bin="${UV_BIN:-uv}"
package_args=()
if [[ -n "${JANUSVLN_WHEELS:-}" ]]; then
  package_args=(--no-index --find-links "$JANUSVLN_WHEELS")
fi
command -v "$uv_bin" >/dev/null || { echo 'Install uv or set UV_BIN.' >&2; exit 1; }
if [[ ! -d "$source_dir" ]]; then
  mkdir -p "$(dirname "$source_dir")"
  git clone https://github.com/MIV-XJTU/JanusVLN.git "$source_dir"
  git -C "$source_dir" checkout --detach "$revision"
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$revision" ]] || {
  echo 'Source revision mismatch; select a fresh JANUSVLN_SOURCE.' >&2; exit 1;
}
[[ -z "$(git -C "$source_dir" status --porcelain --untracked-files=no)" ]] || {
  echo 'Native source has tracked changes; select a clean JANUSVLN_SOURCE.' >&2; exit 1;
}
if [[ ! -d "$env_dir" ]]; then
  "$uv_bin" venv --python "${JANUSVLN_PYTHON:-3.10}" "$env_dir"
fi
python_bin="$env_dir/bin/python"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 10), "JanusVLN requires Python3.10"'
"$python_bin" - "$repo_root/policy/JanusVLN/requirements.txt" <<'PY'
import importlib.metadata as m
import re,sys
for line in open(sys.argv[1]):
    match=re.match(r'^([A-Za-z0-9_.-]+)==([^ ;\\]+)',line.strip())
    if not match: continue
    name,expected=match.groups()
    try: actual=m.version(name)
    except m.PackageNotFoundError: continue
    if actual.split('+')[0] != expected.split('+')[0]:
        raise SystemExit(f'{name}: existing {actual} differs from pinned {expected}; use a fresh JANUSVLN_ENV')
PY
"$uv_bin" pip install --python "$python_bin" "${package_args[@]}" -r policy/JanusVLN/requirements.txt
# Official FlashAttention wheel is pinned and verified by the preparation helper.
"$python_bin" -m policy.JanusVLN.prepare_flash
flash_wheel="${JANUSVLN_FLASH_WHEEL:-$repo_root/checkpoints/JanusVLN/runtime/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl}"
"$uv_bin" pip install --python "$python_bin" --no-deps "$flash_wheel"
"$uv_bin" pip install --python "$python_bin" --no-build-isolation --no-deps -e "$source_dir" -e .
"$uv_bin" pip check --python "$python_bin"
flock "${JANUSVLN_GPU_LOCK:-/tmp/livinpolicylab-gpu-validation.lock}" "$python_bin" - "$source_dir" <<'PY'
import sys,torch,flash_attn
from policy.JanusVLN.native import load_native
load_native(sys.argv[1])
assert torch.cuda.is_available(), 'CUDA is unavailable'
print('JanusVLN imports and CUDA passed:',torch.__version__,flash_attn.__version__,torch.cuda.get_device_name(0),flush=True)
PY
"$python_bin" -m policy.JanusVLN.prepare_assets --root "$asset_dir/checkpoint" --ranges --workers "${JANUSVLN_DOWNLOAD_WORKERS:-16}"
"$python_bin" -m policy.JanusVLN.prepare_assets --root "$asset_dir/extra" --manifest policy/JanusVLN/assets-extra.json --ranges --workers "${JANUSVLN_DOWNLOAD_WORKERS:-16}"
printf 'Installed JanusVLN Base and Extra. Launch: JANUSVLN_VARIANT=base bash policy/JanusVLN/setup_eval_policy_server.sh\n'
