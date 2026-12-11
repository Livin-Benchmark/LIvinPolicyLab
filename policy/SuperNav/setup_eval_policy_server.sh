#!/usr/bin/env bash
# Serve the SuperNav stub model so the benchmark can select deploy.py by policy_name.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python_bin="${SUPERNAV_ENV:-$repo_root/.venv-supernav}/bin/python"
[[ -x "$python_bin" ]] || { echo 'Run policy/SuperNav/install.sh first.' >&2; exit 1; }
export PYTHONUNBUFFERED=1
# Remaining arguments are shared CLI overrides, e.g. port=19031.
exec "$python_bin" setup_policy_server.py --config-path "${SUPERNAV_CONFIG:-policy/SuperNav/deploy.yml}" --overrides "$@"
