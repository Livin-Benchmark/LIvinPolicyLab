#!/usr/bin/env bash
# Isolated native HF installation; requires Linux, git, uv and an NVIDIA driver.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
env_dir="${LIGHTNAV_ENV:-$repo_root/.venv-lightnav0}"
source_dir="${LIGHTNAV_SOURCE:-$repo_root/.model-sources/LightNav-0}"
asset_dir="${LIGHTNAV_ASSETS:-$repo_root/checkpoints/LightNav}"
revision=3015508b70fb6e30bbd66701e94c9b916dcb8df8
uv_bin="${UV_BIN:-uv}"
package_args=()
if [[ -n "${LIGHTNAV_WHEELS:-}" ]]; then
  package_args=(--no-index --find-links "$LIGHTNAV_WHEELS")
fi
command -v "$uv_bin" >/dev/null || { echo 'Install uv or set UV_BIN.' >&2; exit 1; }
if [[ ! -d "$source_dir" ]]; then
  mkdir -p "$(dirname "$source_dir")"
  git init "$source_dir"
  git -C "$source_dir" remote add origin https://github.com/lightorigins/LightNav-0.git
  # Model-only sparse checkout avoids unrelated MuJoCo meshes and demo videos.
  git -C "$source_dir" config remote.origin.promisor true
  git -C "$source_dir" config remote.origin.partialclonefilter blob:none
  git -C "$source_dir" fetch --depth 1 --filter=blob:none origin "$revision"
  git -C "$source_dir" sparse-checkout init --cone
  git -C "$source_dir" sparse-checkout set src
  git -C "$source_dir" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$revision" ]] || {
  echo 'Source revision mismatch; choose a fresh LIGHTNAV_SOURCE directory.' >&2; exit 1;
}
if [[ -n "$(git -C "$source_dir" status --porcelain --untracked-files=no)" ]]; then
  echo 'Native source has modifications; choose a clean LIGHTNAV_SOURCE directory.' >&2; exit 1
fi
if [[ ! -d "$env_dir" ]]; then
  "$uv_bin" venv --python 3.11 "$env_dir"
fi
python_bin="$env_dir/bin/python"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 11), "LightNav-0 requires Python 3.11"'
"$python_bin" - "$repo_root/policy/LightNav/requirements.txt" <<'PY'
import importlib.metadata as m
import re, sys
for line in open(sys.argv[1]):
    match = re.match(r'^([A-Za-z0-9_.-]+)==([^ ;\\]+)', line.strip())
    if not match:
        continue
    name, expected = match.groups()
    try:
        actual = m.version(name)
    except m.PackageNotFoundError:
        continue
    if actual.split('+')[0] != expected:
        raise SystemExit(f'{name}: existing {actual} differs from pinned {expected}; use a fresh LIGHTNAV_ENV')
PY
"$uv_bin" pip install --python "$python_bin" "${package_args[@]}" -r policy/LightNav/requirements.txt
"$uv_bin" pip install --python "$python_bin" "${package_args[@]}" --no-deps --no-build-isolation -e "$source_dir" -e .
"$uv_bin" pip check --python "$python_bin"
flock "${LIVINPOLICYLAB_GPU_LOCK:-/tmp/livinpolicylab-gpu-validation.lock}" "$python_bin" - <<'PY'
import torch, torchvision, transformers
from lightnav.tracking import build_tracking_agent
assert torch.cuda.is_available(), 'CUDA is unavailable'
print('LightNav-0 imports/CUDA passed:', torch.__version__, transformers.__version__, torch.cuda.get_device_name(0), flush=True)
PY
"$python_bin" -m policy.LightNav.prepare_assets --root "$asset_dir"
printf 'Installed official LightNav-0. Launch: bash policy/LightNav/setup_eval_policy_server.sh\n'
