#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
source utils/eval_gpu.sh
[[ "${1:-}" == -- && $# -gt 1 ]] || { echo 'Usage: eval.sh [--policy-gpu N] -- <benchmark client command>' >&2; exit 2; }
shift
port="${OMNINAV_POINTNAV_PORT:-$(bash utils/get_free_port.sh)}"
export POLICY_SERVER_URL="ws://127.0.0.1:$port"
log_dir="${OMNINAV_POINTNAV_LOG_DIR:-$repo_root/runs/omninavpointnav/$(date +%Y%m%d-%H%M%S)-$$}"
mkdir -p "$log_dir"
server_pid=''
cleanup() { local rc=$?; trap - EXIT; if [[ -n "$server_pid" ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi; exit "$rc"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
env "${policy_gpu_env[@]}" bash policy/OmniNavPointNav/setup_eval_policy_server.sh "port=$port" > "$log_dir/server.log" 2>&1 &
server_pid=$!
bash utils/wait_for_policy_server.sh 127.0.0.1 "$port" "$server_pid" OmniNavPointNav "${OMNINAV_POINTNAV_START_TIMEOUT:-900}"
bash policy/OmniNavPointNav/setup_eval_env_client.sh "$@"
