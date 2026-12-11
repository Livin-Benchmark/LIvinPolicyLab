#!/usr/bin/env bash
# Benchmark command is supplied by its maintainer, not a synthetic replacement.
set -euo pipefail
if [[ $# -eq 0 ]]; then
  echo 'Benchmark API not integrated. Supply a client command using POLICY_SERVER_URL.' >&2
  exit 2
fi
: "${POLICY_SERVER_URL:?eval.sh supplies the server URL}"
exec "$@"
