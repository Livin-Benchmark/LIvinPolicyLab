#!/usr/bin/env bash
# Own the stub server process; preserve failures and clean up on every exit path.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
source utils/eval_gpu.sh
if [[ "${1:-}" != -- || $# -lt 2 ]]; then
  echo 'Usage: eval.sh [--policy-gpu N] -- <benchmark client command> [args...]' >&2
  echo 'SuperNav has no synthetic RPC smoke: actions come from the agent in deploy.py.' >&2
  exit 2
fi
shift
python_bin="${SUPERNAV_ENV:-$repo_root/.venv-supernav}/bin/python"
port="${SUPERNAV_PORT:-$(bash utils/get_free_port.sh)}"
"$python_bin" - "$port" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.bind(('127.0.0.1', int(sys.argv[1])))
PY
export POLICY_SERVER_URL="ws://127.0.0.1:$port"
log_dir="${SUPERNAV_LOG_DIR:-$repo_root/runs/supernav/$(date +%Y%m%d-%H%M%S)-$$}"
mkdir -p "$log_dir"
export SUPERNAV_RESULT_DIR="${SUPERNAV_RESULT_DIR:-$log_dir}"
server_pid=''
cleanup() {
  local result=$?
  trap - EXIT
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
env "${policy_gpu_env[@]}" bash policy/SuperNav/setup_eval_policy_server.sh "port=$port" > "$log_dir/server.log" 2>&1 &
server_pid=$!
echo "SuperNav stub server PID=$server_pid; log=$log_dir/server.log"
bash utils/wait_for_policy_server.sh 127.0.0.1 "$port" "$server_pid" SuperNav "${SUPERNAV_START_TIMEOUT:-120}"
bash policy/SuperNav/setup_eval_env_client.sh "$@"
