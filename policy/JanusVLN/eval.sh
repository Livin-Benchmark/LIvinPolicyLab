#!/usr/bin/env bash
# Own the server process; preserve failures and clean up on every exit path.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
source utils/eval_gpu.sh
mode="${1:-}"
if [[ "$mode" != --smoke && "$mode" != -- ]]; then
  echo 'Usage: eval.sh [--policy-gpu N] --smoke | eval.sh -- <benchmark client command> [args...]' >&2
  echo '--smoke checks synthetic RPC inference; it is not navigation evaluation.' >&2
  exit 2
fi
shift
if [[ "$mode" == -- && $# -eq 0 ]]; then
  echo 'A benchmark client command is required after --.' >&2; exit 2
fi
if [[ "$mode" == --smoke && $# -ne 0 ]]; then
  echo '--smoke takes no positional arguments.' >&2; exit 2
fi
python_bin="${JANUSVLN_ENV:-$repo_root/.venv-janusvln}/bin/python"
case "${JANUSVLN_VARIANT:-base}" in
  base) config=policy/JanusVLN/deploy.yml ;;
  extra) config=policy/JanusVLN/deploy-extra.yml ;;
  *) echo 'JANUSVLN_VARIANT must be base or extra' >&2; exit 2 ;;
esac
port="${JANUSVLN_PORT:-$(bash utils/get_free_port.sh)}"
# Fail before loading weights if the selected local port is already occupied.
"$python_bin" - "$port" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.bind(('127.0.0.1', int(sys.argv[1])))
PY
export POLICY_SERVER_URL="ws://127.0.0.1:$port"
log_dir="${JANUSVLN_LOG_DIR:-$repo_root/runs/janusvln/$(date +%Y%m%d-%H%M%S)-$$}"
mkdir -p "$log_dir"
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
env "${policy_gpu_env[@]}" bash policy/JanusVLN/setup_eval_policy_server.sh "port=$port" > "$log_dir/server.log" 2>&1 &
server_pid=$!
echo "JanusVLN server PID=$server_pid; log=$log_dir/server.log"
bash utils/wait_for_policy_server.sh 127.0.0.1 "$port" "$server_pid" JanusVLN "${JANUSVLN_START_TIMEOUT:-360}"
if [[ "$mode" == --smoke ]]; then
  echo 'SYNTHETIC SMOKE ONLY — no benchmark navigation metrics.'
  "$python_bin" -m scripts.smoke_navigation --config-path "$config" \
    --overrides "server_url=$POLICY_SERVER_URL" | tee "$log_dir/smoke.jsonl"
else
  bash policy/JanusVLN/setup_eval_env_client.sh "$@"
fi
