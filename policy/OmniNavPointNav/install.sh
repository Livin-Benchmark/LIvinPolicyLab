#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
source_dir="${OMNINAV_POINTNAV_SOURCE:-$repo_root/.model-sources/OmniNavPointNav}"
[[ -d "$source_dir" ]] || git clone https://github.com/amap-cvlab/OmniNav.git "$source_dir"
git -C "$source_dir" checkout e8b485953c6555e841a3283c3e3a4f7d8d0f24c3
python3.10 -m venv "${OMNINAV_POINTNAV_ENV:-$repo_root/.venv-omninav-pointnav}"
python_bin="${OMNINAV_POINTNAV_ENV:-$repo_root/.venv-omninav-pointnav}/bin/python"
"$python_bin" -m pip install torch==2.6.0 torchvision==0.21.0 transformers==4.51.3 accelerate pillow scipy numpy opencv-python-headless==4.11.0.86 qwen-vl-utils==0.0.10 websockets==15.0.1 msgpack msgpack-numpy pyyaml 'pydantic>=2.5' modelscope
"$python_bin" -m pip install flash-attn==2.7.4.post1 --no-build-isolation
"$python_bin" - "$source_dir" <<'PY'
import sys,shutil
from pathlib import Path
import transformers
source = Path(sys.argv[1]) / 'train_code/transformers-main/src/transformers'
target = Path(transformers.__file__).parent
for path in source.rglob('*.py'):
    dest = target / path.relative_to(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
PY
export OMNINAV_POINTNAV_ASSETS="${OMNINAV_POINTNAV_ASSETS:-$repo_root/checkpoints/OmniNavPointNav}"
"$python_bin" -c 'from modelscope import snapshot_download; import os; snapshot_download("chongchongjj/OmniNav_Slowfast", revision="3159d6893927e7043b837b27eddca090ba47c143", local_dir=os.environ["OMNINAV_POINTNAV_ASSETS"])'
