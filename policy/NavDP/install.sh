#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
source_repo="${NAVDP_REPO:-$repo_root/.model-sources/NavDP}"
[[ -d "$source_repo" ]] || git clone https://github.com/InternRobotics/NavDP.git "$source_repo"
git -C "$source_repo" checkout bff5eb8857f50e082243fb455d312409daabc3aa
python3.10 -m venv "${NAVDP_ENV:-$repo_root/.venv-navdp}"
python_bin="${NAVDP_ENV:-$repo_root/.venv-navdp}/bin/python"
"$python_bin" -m pip install torch==2.6.0 torchvision==0.21.0 diffusers==0.33.1 numpy==1.26.4 pillow==11.2.1 opencv-python-headless==4.11.0.86 matplotlib==3.8.4 huggingface-hub websockets==15.0.1 msgpack msgpack-numpy pyyaml 'pydantic>=2.5'
"$python_bin" - "${NAVDP_ASSETS:-$repo_root/checkpoints/NavDP/navdp_pretrain.ckpt}" <<'PY'
import hashlib, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
destination = Path(sys.argv[1]).resolve()
destination.parent.mkdir(parents=True, exist_ok=True)
path = Path(hf_hub_download('InternRobotics/X-NavDP', 'navdp_pretrain.ckpt',
    revision='7cee38a8d8308874d2b8488783c612f42060ac41', local_dir=destination.parent))
h = hashlib.sha256()
with path.open('rb') as stream:
    for block in iter(lambda: stream.read(8*1024*1024), b''): h.update(block)
if h.hexdigest() != '3bb3ad4ab241e857bb57a4021cc6aab76d5263e81fbf80298d579053ef011947':
    raise ValueError('NavDP checkpoint hash mismatch')
if path.resolve() != destination:
    shutil.copyfile(path, destination)
print('Verified', destination)
PY
