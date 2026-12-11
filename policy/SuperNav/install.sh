#!/usr/bin/env bash
# Linux, git, uv, and an installed, logged-in Codex CLI (`codex login`).
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
env_dir="${SUPERNAV_ENV:-$repo_root/.venv-supernav}"
source_dir="${SUPERNAV_SOURCE:-$repo_root/.model-sources/SuperNav}"
revision=c73678b4e9d974888ecde0df109c743f781f45f9
command -v uv >/dev/null || { echo 'Install uv first.' >&2; exit 1; }
if [[ ! -d "$source_dir" ]]; then
  mkdir -p "$(dirname "$source_dir")"
  git init "$source_dir"
  git -C "$source_dir" remote add origin https://github.com/zju3dv/SuperNav.git
  git -C "$source_dir" fetch --depth 1 origin "$revision"
  git -C "$source_dir" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$revision" ]] || {
  echo 'SuperNav source revision mismatch; select a fresh SUPERNAV_SOURCE.' >&2; exit 1;
}
[[ -d "$env_dir" ]] || uv venv --python 3.12 "$env_dir"
VIRTUAL_ENV="$env_dir" uv pip install -e "$source_dir[agents]" -e "$repo_root"
"$env_dir/bin/python" -c 'import supernav.runtime.codex_agent, mcp.server.fastmcp, yaml'
command -v "${SUPERNAV_CODEX:-codex}" >/dev/null || echo 'Warning: Codex CLI not found on PATH.' >&2
echo "SuperNav $revision installed in $env_dir"
