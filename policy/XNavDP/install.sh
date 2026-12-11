#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
source_repo="${XNAVDP_REPO:-$repo_root/.model-sources/XNavDP}"
revision=bff5eb8857f50e082243fb455d312409daabc3aa
if [[ ! -d "$source_repo" ]]; then
  git clone https://github.com/InternRobotics/NavDP.git "$source_repo"
fi
if [[ -n "$(git -C "$source_repo" status --porcelain)" ]]; then
  echo "Refusing to change a dirty upstream checkout: $source_repo" >&2
  exit 1
fi
git -C "$source_repo" checkout "$revision"
environment="${XNAVDP_ENV:-$repo_root/.venv-xnavdp}"
if [[ ! -x "$environment/bin/python" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.10 "$environment"
  else
    "${PYTHON310:-python3.10}" -m venv "$environment"
  fi
fi
python_bin="$environment/bin/python"
packages=(torch==2.6.0 torchvision==0.21.0 diffusers==0.33.1 numpy==1.26.4
  scipy==1.15.3 pillow==11.2.1 opencv-python-headless==4.11.0.86 matplotlib==3.8.4
  huggingface-hub==0.33.4 websockets==15.0.1 msgpack msgpack-numpy pyyaml 'pydantic>=2.5')
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$python_bin" "${packages[@]}"
else
  "$python_bin" -m pip install "${packages[@]}"
fi
"$python_bin" - "${XNAVDP_ASSETS:-$repo_root/checkpoints/XNavDP/x-navdp_posttrain.ckpt}" <<'PY'
import hashlib
from pathlib import Path
import shutil
import sys
from huggingface_hub import hf_hub_download

destination = Path(sys.argv[1]).resolve()
destination.parent.mkdir(parents=True, exist_ok=True)
path = Path(hf_hub_download('InternRobotics/X-NavDP', 'x-navdp_posttrain.ckpt',
    revision='7cee38a8d8308874d2b8488783c612f42060ac41', local_dir=destination.parent))
h = hashlib.sha256()
with path.open('rb') as stream:
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        h.update(block)
if h.hexdigest() != '267089a81bbbe7a913debda6603f3f1b66a79520370ce953b2d888d793b89f24':
    raise ValueError('XNavDP checkpoint hash mismatch')
if path.resolve() != destination:
    shutil.copyfile(path, destination)
print('Verified', destination)
PY
