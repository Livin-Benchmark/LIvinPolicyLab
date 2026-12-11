#!/usr/bin/env bash
set -euo pipefail
: "${POLICY_SERVER_URL:?eval.sh supplies the policy URL}"
[[ $# -gt 0 ]] || { echo 'Supply a benchmark client command.' >&2; exit 2; }
exec "$@"
