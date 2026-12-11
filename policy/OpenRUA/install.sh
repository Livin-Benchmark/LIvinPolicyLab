#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
source_dir="$repo_root/.model-sources/uni-robot-agent"
revision=d5e8085cebc05e59aaf9e237e24c7a59b1a59708
if [[ ! -d "$source_dir/.git" ]]; then
  git clone https://github.com/Open-RUA/uni-robot-agent.git "$source_dir"
  git -C "$source_dir" checkout "$revision"
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$revision" ]] || { echo 'RUA checkout revision differs from the supported revision.' >&2; exit 1; }
env_dir="${OPENRUA_ENV:-$repo_root/.venv-openrua}"
[[ -x "$env_dir/bin/python" ]] || uv venv --python 3.12 "$env_dir"
uv pip install --python "$env_dir/bin/python" -e "$source_dir" -r policy/OpenRUA/requirements.txt \
  --override policy/OpenRUA/dependency-overrides.txt
