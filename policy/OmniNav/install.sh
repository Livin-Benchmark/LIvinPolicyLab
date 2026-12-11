#!/usr/bin/env bash
# Prepare an independent environment using the released upstream dependencies.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
source_dir="${OMNINAV_SOURCE:-$repo_root/.model-sources/OmniNav}"
[[ -d "$source_dir" ]] || git clone https://github.com/amap-cvlab/OmniNav.git "$source_dir"
git -C "$source_dir" checkout e8b485953c6555e841a3283c3e3a4f7d8d0f24c3
python3.10 -m venv "${OMNINAV_ENV:-$repo_root/.venv-omninav}"
python_bin="${OMNINAV_ENV:-$repo_root/.venv-omninav}/bin/python"
"$python_bin" -m pip install torch==2.6.0 torchvision==0.21.0 transformers==4.51.3 accelerate pillow scipy numpy qwen-vl-utils==0.0.10 websockets==15.0.1 msgpack msgpack-numpy pyyaml 'pydantic>=2.5' opencv-python-headless==4.11.0.86
"$python_bin" -m pip install flash-attn==2.7.4.post1 --no-build-isolation
# Upstream releases the modified model file rather than a complete wheel.
"$python_bin" - "$source_dir" <<'PYCODE'
import sys,shutil
from pathlib import Path
import transformers
source=Path(sys.argv[1])/'train_code/transformers-main/src/transformers'
target=Path(transformers.__file__).parent
for f in source.rglob('*.py'):
    p=target/f.relative_to(source);p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,p)
PYCODE
export OMNINAV_ASSETS="${OMNINAV_ASSETS:-$repo_root/checkpoints/OmniNav}"
"$python_bin" -m pip install modelscope
"$python_bin" -c 'from modelscope import snapshot_download; import os; snapshot_download("chongchongjj/OmniNav", revision="279cd700e0c959f9c5826afac10a28de85b80ca8", local_dir=os.environ["OMNINAV_ASSETS"])'
