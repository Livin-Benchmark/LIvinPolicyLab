#!/usr/bin/env bash
# Model-only native inference; Linux, git, uv and NVIDIA driver required.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
env_dir="${UNINAVID_ENV:-$repo_root/.venv-uninavid}"
source_dir="${UNINAVID_SOURCE:-$repo_root/.model-sources/UniNaVid}"
asset_dir="${UNINAVID_ASSETS:-$repo_root/checkpoints/UniNaVid}"
revision=79ef5ea3fea14c205342d1ab070563d84c7a966a
uv_bin="${UV_BIN:-uv}"
package_args=()
if [[ -n "${UNINAVID_WHEELS:-}" ]]; then
  package_args=(--no-index --find-links "$UNINAVID_WHEELS")
fi
command -v "$uv_bin" >/dev/null || { echo 'Install uv or set UV_BIN.' >&2; exit 1; }
if [[ ! -d "$source_dir" ]]; then
  mkdir -p "$(dirname "$source_dir")"
  git init "$source_dir"
  git -C "$source_dir" remote add origin https://github.com/jzhzhang/Uni-NaVid.git
  git -C "$source_dir" fetch --depth 1 origin "$revision"
  git -C "$source_dir" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$revision" ]] || {
  echo 'Source revision mismatch; select a fresh UNINAVID_SOURCE.' >&2; exit 1;
}
[[ -z "$(git -C "$source_dir" status --porcelain --untracked-files=no)" ]] || {
  echo 'Native source has tracked changes; select a clean UNINAVID_SOURCE.' >&2; exit 1;
}
if [[ ! -d "$env_dir" ]]; then
  "$uv_bin" venv --python 3.10 "$env_dir"
fi
python_bin="$env_dir/bin/python"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 10), "UniNaVid requires Python 3.10"'
# Existing incompatible environments must not be silently replaced.
"$python_bin" - "$repo_root/policy/UniNaVid/requirements.txt" <<'PY'
import importlib.metadata as metadata
import re, sys
for line in open(sys.argv[1]):
    match = re.match(r'^([A-Za-z0-9_.-]+)==([^ ;\\]+)', line.strip())
    if not match:
        continue
    name, expected = match.groups()
    try:
        actual = metadata.version(name)
    except metadata.PackageNotFoundError:
        continue
    if actual.split('+')[0] != expected:
        raise SystemExit(f'{name}: installed {actual}, pinned {expected}; select a fresh UNINAVID_ENV')
PY
"$uv_bin" pip install --python "$python_bin" "${package_args[@]}" -r policy/UniNaVid/requirements.txt
"$uv_bin" pip install --python "$python_bin" "${package_args[@]}" --no-deps -e .
"$uv_bin" pip check --python "$python_bin"
# Keep native package metadata's unused training/UI dependencies out of this runtime.
flock "${UNINAVID_GPU_LOCK:-/tmp/livinpolicylab-gpu-validation.lock}" \
  env PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" - <<'PY'
import torch
from uninavid.model import LlavaLlamaAttForCausalLM
from LivinPolicyLab.policy.UniNaVid.backend import UniNaVidBackend
assert torch.cuda.is_available(), 'CUDA unavailable'
print('UniNaVid native imports and CUDA passed:', torch.cuda.get_device_name(0), flush=True)
PY
"$python_bin" -m policy.UniNaVid.prepare_assets --root "$asset_dir" --source "$source_dir"
printf 'Installed UniNaVid. Launch: bash policy/UniNaVid/setup_eval_policy_server.sh\n'
